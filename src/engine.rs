//! 推論の本体。
//!
//! 全スレッドが同じ関数を同時に走り、出力の列を分け合って計算する。各層で5回だけ待ち合わせる。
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
    /// `hidden` を量子化したもの
    bytes: Vec<u8>,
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
    /// 転置した問い合わせ
    turned: Vec<f32>,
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
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Vnni,
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    Amx,
    #[cfg(target_arch = "aarch64")]
    Dot,
    #[cfg(target_arch = "aarch64")]
    Mmla,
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
            if avx2 && is_x86_feature_detected!("avxvnni") {
                all.push(Level::AvxVnni);
            }
            if avx2 && is_x86_feature_detected!("popcnt") {
                all.push(Level::Avx2);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                all.push(Level::Mmla);
            }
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
    bytes: Shared<u8>,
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
            bytes: vec![],
            logits: vec![],
            local: (0..threads).map(|_| Local::default()).collect(),
            model,
        }
    }

    pub fn model(&self) -> &Model {
        &self.model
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

    /// トークンを続きに加え、すべての位置のlogitsを返す。1つずつ [`Self::feed`] に渡したときと、
    /// 丸め誤差を除いて同じ値になる。
    pub fn feed_each(&mut self, ids: &[u32]) -> Result<impl Iterator<Item = &[f32]>> {
        self.pass(ids, Unit::Each, 0..ids.len())?;
        let vocab = self.model.vocab;
        Ok(self.logits.chunks_exact(vocab.next_multiple_of(NR)).take(ids.len()).map(move |l| &l[..vocab]))
    }

    fn pass(&mut self, ids: &[u32], unit: Unit, wanted: Range<usize>) -> Result<()> {
        if ids.is_empty() {
            return Err(Error::new("トークンがありません"));
        }
        if self.len + ids.len() > self.model.context {
            return Err(Error::new(format!("{}トークンを超えました", self.model.context)));
        }
        if ids.iter().any(|&id| id as usize >= self.model.vocab) {
            return Err(Error::new("語彙にないトークンです"));
        }
        let m = &*self.model;
        let (n, d) = (ids.len(), m.width);
        let grow = |v: &mut Vec<f32>, n| {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        };
        grow(&mut self.x, n * d);
        grow(&mut self.attention, n * d);
        let hidden = n * m.layers.iter().map(|l| l.up.scale.len()).max().unwrap_or(0);
        grow(&mut self.hidden, hidden);
        self.bytes.resize(hidden.max(self.bytes.len()), 0);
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
            bytes: Shared::new(&mut self.bytes),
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
                Level::AvxVnni => run_avx_vnni(&pass, id),
                #[cfg(target_arch = "x86_64")]
                Level::Vnni => run_vnni(&pass, id),
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                Level::Amx => run_amx(&pass, id),
                #[cfg(target_arch = "aarch64")]
                Level::Dot => run_dot(&pass, id),
                #[cfg(target_arch = "aarch64")]
                Level::Mmla => run_mmla(&pass, id),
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx_vnni(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::AvxVnni>(p, id) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn run_dot(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Dot>(p, id) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod,i8mm")]
unsafe fn run_mmla(p: &Pass, id: usize) {
    unsafe { run::<crate::kernel::Mmla>(p, id) }
}

/// # Safety
/// CPUが `C` の命令に対応していて、`0..p.threads` の全員が1回ずつ呼ぶこと。
#[inline(always)]
unsafe fn run<C: Cpu>(p: &Pass, id: usize) {
    let (m, d) = (p.model, p.model.width);
    // SAFETY: Localは自分の番号のものだけを書き換える。ほかのスレッドがrangesを読むのは、待ち合わせのあと。
    let me = unsafe { &mut p.local.get(id..id + 1)[0] };
    let mine = share(d / NR, id, p.threads);
    let (recur, last) = (m.recur(), m.depth() - 1);
    for slot in 0..=last {
        let l = match slot {
            0 => 0,
            _ if slot == last => m.layers.len() - 1,
            _ => 1 + (slot - 1) % recur,
        };
        if l == 1 {
            // 繰り返しの最初に、何回目かで決まる値を足す。
            let bias = &m.loops[(slot - 1) / recur][mine.start * NR..mine.end * NR];
            for row in 0..p.n {
                // SAFETY: スレッドごとに別の列。
                let x = unsafe { p.x.get(row * d + mine.start * NR..row * d + mine.end * NR) };
                for (x, &b) in x.iter_mut().zip(bias) {
                    *x += b;
                }
            }
            p.barrier.wait();
        }
        // SAFETY: 命令への対応は呼び出し元が保証し、全員が同じ層を同時に走る。
        unsafe { layer::<C>(p, me, id, &m.layers[l], slot) };
    }
    unsafe { head::<C>(p, me, id) };
    C::finish();
}

// ここから下の関数は、CPU向けの命令を使えるように、かならず `run_*` の中に展開させる。クロージャは2か所から
// 呼ぶと展開されず、命令が1つずつ関数呼び出しになって数倍遅くなるので、`C::V` を使う部分には使わない。

/// 仕事のうち、`id` 番のスレッドの担当
fn share(all: usize, id: usize, threads: usize) -> Range<usize> {
    all * id / threads..all * (id + 1) / threads
}

/// logitsを求める。
#[inline(always)]
unsafe fn head<C: Cpu>(p: &Pass, me: &mut Local, id: usize) {
    let (m, d) = (p.model, p.model.width);
    // SAFETY: 最後の待ち合わせのあとなので、xはもう誰も書かない。
    let x = unsafe { p.x.get(p.wanted.start * d..p.wanted.end * d) };
    // logitsは最後の行だけか、1行ごとの範囲で求めるので、いつも1行ごとでよい。
    unsafe { normalize::<C::V>(me, x, &m.norm, Unit::Each) };
    for panel in share(m.head.panels(), id, p.threads) {
        let out = Put { out: &p.logits, stride: m.head.scale.len(), start: panel * NR };
        // SAFETY: パネルごとに別の列。
        unsafe { product::<C>(&m.head, &me.bytes, &me.scales, panel, out) };
    }
}

/// 1つの層に通す。`slot` は、繰り返しも数えた層の番号
#[inline(always)]
unsafe fn layer<C: Cpu>(p: &Pass, me: &mut Local, id: usize, l: &Layer, slot: usize) {
    let (m, d, n, x) = (p.model, p.model.width, p.n, &p.x);
    let (w, units) = (m.head_width, d / NR);
    let mine = share(units, id, p.threads);
    me.normed.resize(n * d, 0.0);
    me.scores.resize(m.context * if n >= math::ENOUGH { L } else { 1 }, 0.0);
    me.turned.resize(w * L, 0.0);
    me.qkv.resize(n * d * 3, 0.0);

    // SAFETY(以下すべて): 書く列はスレッドごとに別で、読むのは待ち合わせのあと。
    unsafe { normalize::<C::V>(me, x.get(0..n * d), &l.norm[0], p.unit) };
    for u in mine.clone() {
        for part in 0..3 {
            let out = Shared::new(&mut me.qkv);
            unsafe {
                let out = Put { out: &out, stride: units * 3 * NR, start: (u * 3 + part) * NR };
                product::<C>(&l.qkv, &me.bytes, &me.scales, part * units + u, out)
            };
        }
    }
    let size = m.context * w;
    me.ranges.clear();
    me.ranges.resize(n, [0.0; 2]);
    for head in mine.start * NR / w..mine.end * NR / w {
        let at = (slot * d / w + head) * size;
        // SAFETY: ヘッドごとに1つのスレッドだけが触る。
        let (keys, values) = unsafe { (p.keys.get(at..at + size), p.values.get(at..at + size)) };
        let (u, inner) = (head * w / NR, head * w % NR);
        let place = |row: usize, part: usize| {
            let at = ((row * units + u) * 3 + part) * NR + inner;
            at..at + w
        };
        for row in 0..n {
            let pos = p.start + row;
            let (cos, sin) = (&m.cos[pos * w / 2..][..w / 2], &m.sin[pos * w / 2..][..w / 2]);
            math::rope(&mut me.qkv[place(row, 0)], cos, sin);
            math::rope(&mut me.qkv[place(row, 1)], cos, sin);
            keys[pos * w..][..w].copy_from_slice(&me.qkv[place(row, 1)]);
            values[pos * w..][..w].copy_from_slice(&me.qkv[place(row, 2)]);
        }
        // SAFETY: 行ごとに別の場所で、このヘッドの列には、ほかのスレッドが触らない。
        let out = |row: usize| unsafe { p.attention.get(row * d + head * w..row * d + (head + 1) * w) };
        let mut row = 0;
        while row < n {
            let rows = (n - row).min(math::GROUP);
            let start = p.start + row;
            if rows >= math::ENOUGH {
                for i in 0..rows {
                    for (j, &q) in me.qkv[place(row + i, 0)].iter().enumerate() {
                        me.turned[j * L + i] = q;
                    }
                }
                let ranges = &mut me.ranges[row..row + rows];
                // SAFETY: 命令への対応は呼び出し元が保証する。
                unsafe {
                    math::attend::<C::V>(&me.turned, keys, values, start, w, &mut me.scores, ranges, |i| {
                        out(row + i).as_mut_ptr()
                    });
                }
                row += rows;
                continue;
            }
            let len = start + 1;
            let scores = &mut me.scores[..len.next_multiple_of(L)];
            // SAFETY: 同上。
            let range = unsafe {
                math::scores::<C::V>(&me.qkv[place(row, 0)], keys, scores);
                math::softmax::<C::V>(scores, len);
                math::mix::<C::V>(&scores[..len], values, out(row))
            };
            me.ranges[row] = math::wider(me.ranges[row], range);
            row += 1;
        }
    }
    p.barrier.wait();

    unsafe { agree(p, me) };
    unsafe { quantize::<C::V>(&mut me.bytes, &me.scales, p.attention.get(0..n * d), d) };
    unsafe { add::<C>(x, &me.bytes, &me.scales, &l.o, mine.clone()) };
    p.barrier.wait();

    unsafe { normalize::<C::V>(me, x.get(0..n * d), &l.norm[1], p.unit) };
    let hidden = l.up.scale.len();
    me.ranges.clear();
    me.ranges.resize(n, [0.0; 2]);
    let ups = share(l.up.panels(), id, p.threads);
    for panel in ups.clone() {
        unsafe {
            let out = Gelu { out: &p.hidden, stride: hidden, start: panel * NR, ranges: &mut me.ranges };
            product::<C>(&l.up, &me.bytes, &me.scales, panel, out);
        }
    }
    p.barrier.wait();

    // 行ごとに広いので、量子化も自分の列だけにして分け合う。
    unsafe { agree(p, me) };
    for (row, &scale) in me.scales.iter().enumerate() {
        let mine = row * hidden + ups.start * NR..row * hidden + ups.end * NR;
        unsafe { math::quantize::<C::V>(p.hidden.get(mine.clone()), scale, p.bytes.get(mine)) };
    }
    p.barrier.wait();
    unsafe { add::<C>(x, p.bytes.get(0..n * hidden), &me.scales, &l.down, mine) };
    p.barrier.wait();
}

/// 1パネルぶんの積
type Row<V> = [V; NR / L];

/// 行列積の結果の使い道。書く場所は `start + row * stride` から
trait Out<V> {
    /// # Safety
    /// CPUが `V` の命令に対応していて、ほかのスレッドが同じ場所に触らないこと。
    unsafe fn row(&mut self, row: usize, y: &Row<V>);
}

/// そのまま書く
struct Put<'a> {
    out: &'a Shared<f32>,
    stride: usize,
    start: usize,
}

impl<V: Simd> Out<V> for Put<'_> {
    #[inline(always)]
    unsafe fn row(&mut self, row: usize, y: &Row<V>) {
        let at = self.start + row * self.stride;
        unsafe {
            for (y, out) in y.iter().zip(self.out.get(at..at + NR).as_chunks_mut::<L>().0) {
                y.store(out.as_mut_ptr());
            }
        }
    }
}

/// 元の値に足す
struct Add<'a> {
    out: &'a Shared<f32>,
    stride: usize,
    start: usize,
}

impl<V: Simd> Out<V> for Add<'_> {
    #[inline(always)]
    unsafe fn row(&mut self, row: usize, y: &Row<V>) {
        let at = self.start + row * self.stride;
        unsafe {
            for (y, out) in y.iter().zip(self.out.get(at..at + NR).as_chunks_mut::<L>().0) {
                V::load(out.as_ptr()).add(*y).store(out.as_mut_ptr());
            }
        }
    }
}

/// GELUをかけて書き、行ごとの最小と最大を広げる
struct Gelu<'a> {
    out: &'a Shared<f32>,
    stride: usize,
    start: usize,
    ranges: &'a mut [[f32; 2]],
}

impl<V: Simd> Out<V> for Gelu<'_> {
    #[inline(always)]
    unsafe fn row(&mut self, row: usize, y: &Row<V>) {
        let at = self.start + row * self.stride;
        unsafe {
            let mut range = math::Range::new();
            for (y, out) in y.iter().zip(self.out.get(at..at + NR).as_chunks_mut::<L>().0) {
                let v = math::gelu(*y);
                v.store(out.as_mut_ptr());
                range.add(v);
            }
            self.ranges[row] = math::wider(self.ranges[row], range.get());
        }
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

/// 全員が分担して求めた値の範囲から、量子化の幅を決めて `scales` に置く。
///
/// # Safety
/// 全員が `ranges` を書き終えて、待ち合わせたあとであること。
unsafe fn agree(p: &Pass, me: &mut Local) {
    me.all.clear();
    me.all.resize(me.ranges.len(), [0.0; 2]);
    for id in 0..p.threads {
        // SAFETY: この間は、どのスレッドもrangesを書き換えない。
        let theirs = unsafe { &*std::ptr::addr_of!((*p.local.0.add(id)).ranges) };
        for (r, &t) in me.all.iter_mut().zip(theirs) {
            *r = math::wider(*r, t);
        }
    }
    scales(&mut me.scales, &me.all, p.unit);
}

/// `x` の担当の列に、行列積を足す。
#[inline(always)]
unsafe fn add<C: Cpu>(
    x: &Shared<f32>,
    bytes: &[u8],
    scales: &[(f32, i32)],
    m: &Matrix,
    panels: Range<usize>,
) {
    let d = m.outputs;
    for panel in panels {
        // SAFETY: パネルごとに別の列。
        unsafe {
            let out = Add { out: x, stride: d, start: panel * NR };
            product::<C>(m, bytes, scales, panel, out);
        }
    }
}

/// 全部の行と、1パネルの積を求め、行ごとに `out` に渡す。
#[inline(always)]
unsafe fn product<C: Cpu>(
    m: &Matrix,
    bytes: &[u8],
    scales: &[(f32, i32)],
    panel: usize,
    mut out: impl Out<C::V>,
) {
    let stride = bytes.len() / scales.len();
    assert!(stride >= m.groups() * 4 && C::ROWS <= ROWS);
    let (sums, widths) = (&m.sums[panel * NR..][..NR], &m.scale[panel * NR..][..NR]);
    let mut acc = [std::mem::MaybeUninit::<[i32; NR]>::uninit(); ROWS];
    // 同じ重みを何度か使う間に、次のパネルを呼び込んでおく。最後のパネルの次は、領域の外を指すが読まない。
    let p = m.panel(panel);
    let (times, all) = (scales.len().div_ceil(C::ROWS), p.groups * 4);
    let lines = if scales.len() < 4 { 0 } else { all.div_ceil(times) };
    for (block, scales) in scales.chunks(C::ROWS).enumerate() {
        let start = block * C::ROWS;
        let rows = scales.len();
        let ahead = p.w.wrapping_add((all + block * lines) * 64);
        let x = Rows {
            x: bytes[start * stride..].as_ptr(),
            stride,
            rows,
            out: acc.as_mut_ptr().cast(),
            ahead,
            lines,
        };
        // SAFETY: 大きさは確かめた。命令への対応は呼び出し元が保証する。
        unsafe { C::panel(p, x) };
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
                out.row(start + row, &y);
            }
        }
    }
}
