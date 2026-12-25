//! 推論の本体。
//!
//! 全スレッドが同じ関数を同時に走り、出力の列を分け合って計算する。各層で4回だけ待ち合わせる。
use std::ops::Range;
use std::sync::Arc;

use crate::kernel::{Cpu, NR, Portable, ROWS, Rows};
use crate::math;
use crate::memory::Buffer;
use crate::model::{Layer, Matrix, Model};
use crate::pool::{Barrier, Pool};
use crate::simd::{L, Simd};
use crate::{Error, Result};

/// 会話1つぶんの状態
pub struct Session {
    model: Arc<Model>,
    pool: Pool,
    level: Level,
    len: usize,
    /// 層ごとに、ヘッド、トークン、次元の順
    keys: Buffer<f32>,
    values: Buffer<f32>,
    x: Vec<f32>,
    attention: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    local: Vec<Local>,
}

/// スレッドごとの作業場所
#[derive(Default)]
#[repr(align(128))]
struct Local {
    normed: Vec<f32>,
    /// qkvの出力のうち、担当する列
    qkv: Vec<f32>,
    bytes: Vec<u8>,
    scales: Vec<(f32, i32)>,
    scores: Vec<f32>,
    /// 担当した列の、行ごとの最小と最大。待ち合わせのあとで、ほかのスレッドが読む
    ranges: Vec<[f32; 2]>,
    /// 全員の `ranges` をまとめたもの
    all: Vec<[f32; 2]>,
}

/// 量子化の範囲を、どの単位で決めるか
#[derive(Clone, Copy, PartialEq)]
enum Unit {
    /// 渡したトークン全部で1組。ONNX Runtimeでまとめて渡したときと同じ
    Whole,
    /// 1トークンごと。1つずつ渡したときと同じ
    Each,
}

/// 計算に使う命令
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Vnni,
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    Amx,
    #[cfg(target_arch = "aarch64")]
    Dot,
}

impl Level {
    /// このCPUで使えるもの。速い順
    pub fn all() -> Vec<Level> {
        let mut all = vec![];
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            if avx2
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
            {
                #[cfg(target_os = "linux")]
                if crate::kernel::allow_amx() {
                    all.push(Level::Amx);
                }
                all.push(Level::Vnni);
            }
            if avx2 {
                all.push(Level::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            all.push(Level::Dot);
        }
        all.push(Level::Portable);
        all
    }
}

/// スレッドどうしで分け合って書く配列。書く範囲が重ならないことは、使う側が守る
struct Shared<T>(*mut T, usize);

// SAFETY: 重ならない範囲だけを書き、読むのは待ち合わせのあとなので、同時に触らない。
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    fn new(v: &mut [T]) -> Self {
        Shared(v.as_mut_ptr(), v.len())
    }

    /// # Safety
    /// 返したスライスが生きている間、ほかのスレッドが同じ範囲に触らないこと。
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn get(&self, r: Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.1);
        // SAFETY: 範囲は確かめた。重ならないことは呼び出し元が保証する。
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start), r.len()) }
    }
}

struct Pass<'a> {
    model: &'a Model,
    unit: Unit,
    /// 前から残っているトークンの数と、今回の数
    start: usize,
    n: usize,
    /// logitsを出す行
    wanted: Range<usize>,
    threads: usize,
    barrier: Barrier,
    keys: Shared<f32>,
    values: Shared<f32>,
    x: Shared<f32>,
    attention: Shared<f32>,
    hidden: Shared<f32>,
    logits: Shared<f32>,
    local: Shared<Local>,
}

impl Session {
    pub fn new(model: Arc<Model>, threads: usize) -> Session {
        Session::with_level(model, threads, Level::all()[0])
    }

    /// 使う命令を指定する。`level` は [`Level::all`] にあるもの
    pub fn with_level(model: Arc<Model>, threads: usize, level: Level) -> Session {
        assert!(Level::all().contains(&level), "このCPUでは使えない命令です");
        // パネルより多いスレッドには、分ける仕事がない。
        let threads = threads.clamp(1, model.width / NR);
        let cache = model.depth() * model.context * model.width;
        Session {
            pool: Pool::new(threads),
            level,
            len: 0,
            keys: Buffer::new(cache),
            values: Buffer::new(cache),
            x: vec![],
            attention: vec![],
            hidden: vec![],
            logits: vec![],
            local: (0..threads).map(|_| Local::default()).collect(),
            model,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 先頭の `len` トークンだけを残して忘れる。
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// トークンを続きに加え、最後の位置のlogitsを返す。ONNX Runtimeに同じ `ids` を渡したときと同じ計算をする。
    pub fn feed(&mut self, ids: &[u32]) -> Result<&[f32]> {
        self.pass(ids, Unit::Whole, ids.len().saturating_sub(1)..ids.len())?;
        Ok(&self.logits[..self.model.vocab])
    }

    /// トークンを続きに加え、すべての位置のlogitsを返す。1つずつ [`Self::feed`] に渡したときと同じ値になる。
    pub fn feed_each(&mut self, ids: &[u32]) -> Result<impl Iterator<Item = &[f32]>> {
        self.pass(ids, Unit::Each, 0..ids.len())?;
        let vocab = self.model.vocab;
        Ok(self.logits.chunks_exact(vocab.next_multiple_of(NR)).take(ids.len()).map(move |l| &l[..vocab]))
    }

    fn pass(&mut self, ids: &[u32], unit: Unit, wanted: Range<usize>) -> Result<()> {
        let m = &*self.model;
        let (n, d) = (ids.len(), m.width);
        if n == 0 {
            return Err(Error::new("トークンがありません"));
        }
        if self.len + n > m.context {
            return Err(Error::new(format!("{}トークンを超えました", m.context)));
        }
        if ids.iter().any(|&id| id as usize >= m.vocab) {
            return Err(Error::new("語彙にないトークンです"));
        }
        let grow = |v: &mut Vec<f32>, n| {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        };
        grow(&mut self.x, n * d);
        grow(&mut self.attention, n * d);
        grow(&mut self.hidden, n * m.layers.iter().map(|l| l.up.scale.len()).max().unwrap_or(0));
        grow(&mut self.logits, wanted.len() * m.head.scale.len());
        for (x, &id) in self.x.chunks_exact_mut(d).zip(ids) {
            x.copy_from_slice(m.embedding(id));
        }
        let threads = self.pool.threads();
        let pass = Pass {
            model: m,
            unit,
            start: self.len,
            n,
            wanted,
            threads,
            barrier: Barrier::new(threads),
            keys: Shared::new(&mut self.keys),
            values: Shared::new(&mut self.values),
            x: Shared::new(&mut self.x),
            attention: Shared::new(&mut self.attention),
            hidden: Shared::new(&mut self.hidden),
            logits: Shared::new(&mut self.logits),
            local: Shared::new(&mut self.local),
        };
        let level = self.level;
        // SAFETY: levelは、作るときにCPUが対応していることを確かめた。
        self.pool.run(&|id| unsafe {
            match level {
                Level::Portable => run::<Portable>(&pass, id),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => run_avx2(&pass, id),
                #[cfg(target_arch = "x86_64")]
                Level::Vnni => run_vnni(&pass, id),
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                Level::Amx => run_amx(&pass, id),
                #[cfg(target_arch = "aarch64")]
                Level::Dot => run_dot(&pass, id),
            }
        });
        self.len += n;
        Ok(())
    }
}

// 小数の計算も含めた全体を、それぞれのCPU向けにコンパイルさせる。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn run_vnni(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Vnni>(p, id) }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
unsafe fn run_amx(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Amx>(p, id) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Avx2>(p, id) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn run_dot(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Dot>(p, id) }
}

/// # Safety
/// CPUが `C` の命令に対応していて、`0..p.threads` の全員が1回ずつ呼ぶこと。
#[inline(always)]
unsafe fn run<C: Cpu>(p: &Pass, id: usize) {
    let (m, d) = (p.model, p.model.width);
    let mine = |all: usize| all * id / p.threads..all * (id + 1) / p.threads;
    // SAFETY: Localは自分の番号のものだけを書き換える。ほかのスレッドがrangesを読むのは、待ち合わせのあと。
    let me = unsafe { &mut p.local.get(id..id + 1)[0] };
    let w = m.head_width;
    let units = d / NR;
    me.normed.resize(p.n * d, 0.0);
    me.scores.resize(m.context, 0.0);
    me.qkv.resize(p.n * d * 3, 0.0);
    let last = m.layers.len() - 1;
    for slot in 0..m.depth() {
        let recur = m.recur();
        let l: &Layer = &m.layers[if slot == 0 { 0 } else if slot == m.depth() - 1 { last } else { 1 + (slot - 1) % recur }];
        // SAFETY: xはどのスレッドも読むだけで、書くのは待ち合わせのあと。
        let x = unsafe { p.x.get(0..p.n * d) };
        let bias = if (1..m.depth() - 1).contains(&slot) && (slot - 1) % recur == 0 {
            Some(&m.loops[(slot - 1) / recur])
        } else {
            None
        };
        // 繰り返しの最初に足す値は、担当の列だけを足して待ち合わせる。
        if let Some(bias) = bias {
            let r = mine(units);
            for x in x.chunks_exact_mut(d) {
                for (x, &b) in x[r.start * NR..r.end * NR].iter_mut().zip(&bias[r.start * NR..]) {
                    *x += b;
                }
            }
            p.barrier.wait();
        }

        unsafe { normalize::<C::V>(me, x, &l.norm[0], p.unit) };
        let r = mine(units);
        for u in r.clone() {
            for part in 0..3 {
                let out = Shared::new(&mut me.qkv);
                // SAFETY: 自分の作業場所に書く。
                unsafe {
                    product::<C>(&l.qkv, &me.bytes, &me.scales, part * units + u, |row, y| {
                        put(y, out.get(((row * units + u) * 3 + part) * NR..((row * units + u) * 3 + part + 1) * NR));
                    })
                };
            }
        }
        let size = m.context * w;
        me.ranges.clear();
        me.ranges.resize(p.n, [0.0; 2]);
        for head in r.start * NR / w..r.end * NR / w {
            let at = (slot * d / w + head) * size;
            // SAFETY: ヘッドごとに1つのスレッドだけが触る。
            let (keys, values) = unsafe { (p.keys.get(at..at + size), p.values.get(at..at + size)) };
            let (u, inner) = (head * w / NR, head * w % NR);
            let place = |row: usize, part: usize| {
                let at = ((row * units + u) * 3 + part) * NR + inner;
                at..at + w
            };
            for row in 0..p.n {
                let pos = p.start + row;
                let (cos, sin) = (&m.cos[pos * w / 2..][..w / 2], &m.sin[pos * w / 2..][..w / 2]);
                math::rope(&mut me.qkv[place(row, 0)], cos, sin);
                math::rope(&mut me.qkv[place(row, 1)], cos, sin);
                keys[pos * w..][..w].copy_from_slice(&me.qkv[place(row, 1)]);
                values[pos * w..][..w].copy_from_slice(&me.qkv[place(row, 2)]);
            }
            for row in 0..p.n {
                let len = p.start + row + 1;
                let scores = &mut me.scores[..len.next_multiple_of(L)];
                // SAFETY: ヘッドごとに別の列。
                let range = unsafe {
                    math::scores::<C::V>(&me.qkv[place(row, 0)], keys, scores);
                    math::softmax::<C::V>(scores, len);
                    let out = p.attention.get(row * d + head * w..row * d + (head + 1) * w);
                    math::mix::<C::V>(&scores[..len], values, out)
                };
                me.ranges[row] = math::wider(me.ranges[row], range);
            }
        }
        p.barrier.wait();

        // SAFETY: 書く側は待ち合わせの前に終わっている。
        unsafe { gather::<C::V>(p, me, p.attention.get(0..p.n * d), d) };
        unsafe { add::<C>(p, me, &l.o, mine(units)) };
        p.barrier.wait();

        unsafe { normalize::<C::V>(me, x, &l.norm[1], p.unit) };
        let hidden = l.up.scale.len();
        me.ranges.clear();
        me.ranges.resize(p.n, [0.0; 2]);
        for panel in mine(l.up.panels()) {
            // SAFETY: パネルごとに別の列。
            unsafe {
                product::<C>(&l.up, &me.bytes, &me.scales, panel, |row, y| {
                    let mut range = math::Range::new();
                    let out = p.hidden.get(row * hidden + panel * NR..row * hidden + (panel + 1) * NR);
                    for (y, out) in y.iter().zip(out.as_chunks_mut::<L>().0) {
                        let v = math::gelu(*y);
                        v.store(out.as_mut_ptr());
                        range.add(v);
                    }
                    me.ranges[row] = math::wider(me.ranges[row], range.get());
                });
            }
        }
        p.barrier.wait();

        // SAFETY: 同上。
        unsafe { gather::<C::V>(p, me, p.hidden.get(0..p.n * hidden), hidden) };
        unsafe { add::<C>(p, me, &l.down, mine(units)) };
        p.barrier.wait();
    }

    // SAFETY: 最後の待ち合わせのあとなので、xはもう誰も書かない。
    let x = unsafe { p.x.get(p.wanted.start * d..p.wanted.end * d) };
    // logitsは最後の行だけか、1行ごとの範囲で求めるので、いつも1行ごとでよい。
    unsafe { normalize::<C::V>(me, x, &m.norm, Unit::Each) };
    let width = m.head.scale.len();
    for panel in mine(m.head.panels()) {
        // SAFETY: パネルごとに別の列。
        unsafe {
            product::<C>(&m.head, &me.bytes, &me.scales, panel, |row, y| {
                put(y, p.logits.get(row * width + panel * NR..row * width + (panel + 1) * NR));
            });
        }
    }
    C::finish();
}

/// 1パネルぶんの積
type Row<V> = [V; NR / L];

#[inline(always)]
unsafe fn put<V: Simd>(y: &Row<V>, out: &mut [f32]) {
    for (y, out) in y.iter().zip(out.as_chunks_mut::<L>().0) {
        unsafe { y.store(out.as_mut_ptr()) };
    }
}

/// 正規化してから量子化し、`bytes` と `scales` に置く。
#[inline(always)]
unsafe fn normalize<V: Simd>(me: &mut Local, x: &[f32], w: &[f32], unit: Unit) {
    let d = w.len();
    me.ranges.clear();
    for (x, out) in x.chunks_exact(d).zip(me.normed.chunks_exact_mut(d)) {
        me.ranges.push(unsafe { math::rms_norm::<V>(x, w, out) });
    }
    scales(&mut me.scales, &me.ranges, unit);
    unsafe { quantize::<V>(&mut me.bytes, &me.scales, &me.normed[..x.len()], d) };
}

fn scales(out: &mut Vec<(f32, i32)>, ranges: &[[f32; 2]], unit: Unit) {
    out.clear();
    if unit == Unit::Whole {
        let whole = ranges.iter().fold([0.0; 2], |a, &b| math::wider(a, b));
        out.resize(ranges.len(), math::scale(whole));
    } else {
        out.extend(ranges.iter().map(|&r| math::scale(r)));
    }
}

#[inline(always)]
unsafe fn quantize<V: Simd>(bytes: &mut Vec<u8>, scales: &[(f32, i32)], x: &[f32], d: usize) {
    bytes.resize(x.len(), 0);
    for ((x, out), &s) in x.chunks_exact(d).zip(bytes.chunks_exact_mut(d)).zip(scales) {
        unsafe { math::quantize::<V>(x, s, out) };
    }
}

/// 全員が分担して求めた `x` を量子化する。
///
/// # Safety
/// 全員が `ranges` を書き終えて、待ち合わせたあとであること。
#[inline(always)]
unsafe fn gather<V: Simd>(p: &Pass, me: &mut Local, x: &[f32], d: usize) {
    me.all.clear();
    me.all.resize(p.n, [0.0; 2]);
    for id in 0..p.threads {
        // SAFETY: この間は、どのスレッドもrangesを書き換えない。
        let theirs = unsafe { &*std::ptr::addr_of!((*p.local.0.add(id)).ranges) };
        for (r, &t) in me.all.iter_mut().zip(theirs) {
            *r = math::wider(*r, t);
        }
    }
    scales(&mut me.scales, &me.all, p.unit);
    unsafe { quantize::<V>(&mut me.bytes, &me.scales, x, d) };
}

/// `x` の担当の列に、行列積を足す。
#[inline(always)]
unsafe fn add<C: Cpu>(p: &Pass, me: &Local, m: &Matrix, panels: Range<usize>) {
    let d = m.outputs;
    for panel in panels {
        // SAFETY: パネルごとに別の列。
        unsafe {
            product::<C>(m, &me.bytes, &me.scales, panel, |row, y| {
                let x = p.x.get(row * d + panel * NR..row * d + (panel + 1) * NR);
                for (y, x) in y.iter().zip(x.as_chunks_mut::<L>().0) {
                    C::V::load(x.as_ptr()).add(*y).store(x.as_mut_ptr());
                }
            });
        }
    }
}

/// 全部の行と、1パネルの積を求め、行ごとに `out` に渡す。
#[inline(always)]
unsafe fn product<C: Cpu>(
    m: &Matrix, bytes: &[u8], scales: &[(f32, i32)], panel: usize, mut out: impl FnMut(usize, &Row<C::V>),
) {
    let stride = bytes.len() / scales.len();
    assert!(stride >= m.groups() * 4 && C::ROWS <= ROWS);
    let (sums, widths) = (&m.sums[panel * NR..][..NR], &m.scale[panel * NR..][..NR]);
    let mut acc = [std::mem::MaybeUninit::<[i32; NR]>::uninit(); ROWS];
    for (block, scales) in scales.chunks(C::ROWS).enumerate() {
        let start = block * C::ROWS;
        let rows = scales.len();
        let x = Rows { x: bytes[start * stride..].as_ptr(), stride, rows, out: acc.as_mut_ptr().cast() };
        // SAFETY: 大きさは確かめた。命令への対応は呼び出し元が保証する。
        unsafe { C::panel(m.panel(panel), m.groups(), x) };
        for (row, (acc, &(scale, zero))) in acc.iter_mut().zip(scales).enumerate() {
            // SAFETY: panelがrows行ぶん書いた。
            let acc = unsafe { acc.assume_init_mut() };
            let zero = zero - C::OFFSET;
            for (a, &s) in acc.iter_mut().zip(sums) {
                *a -= zero * s;
            }
            // SAFETY: どれもNR個ある。
            unsafe {
                let mut y = [C::V::splat(0.0); NR / L];
                for (i, y) in y.iter_mut().enumerate() {
                    let width = C::V::load(widths.as_ptr().add(i * L)).mul(C::V::splat(scale));
                    *y = C::V::load_i32(acc.as_ptr().add(i * L)).mul(width);
                }
                out(start + row, &y);
            }
        }
    }
}
