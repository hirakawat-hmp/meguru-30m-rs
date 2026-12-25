//! 8ビット整数の行列積。CPUごとの命令は、ここだけで使う。
//!
//! 重みは、出力64列ごとの「パネル」に分けて、計算する順に並べてある。パネルの中は、入力4個ぶんの重み
//! (64列×4個 = 256バイト)が、入力の順に並ぶ。

use crate::simd::{self, Simd};

/// パネルの列数
pub const NR: usize = 64;
/// 1回に計算する行数の上限。CPUごとの [`Cpu::ROWS`] は、これ以下
pub const ROWS: usize = 16;

/// 1パネルの重み
#[derive(Clone, Copy)]
pub struct Panel {
    /// `groups * 256` バイト
    pub w: *const i8,
    pub groups: usize,
    /// 入力4個の組ごとに、同じ列で隣りあう2つの重みの、大きさの和の最大。8の倍数に切り上げた長さがある
    pub peaks: *const u8,
}

/// 入力の数行と、出力の置き場
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *const u8,
    /// 次の行までのバイト数
    pub stride: usize,
    pub rows: usize,
    pub out: *mut [i32; NR],
    /// 計算と並行してL2に呼び込む、これから使う重みの場所と、その長さ(64バイトの何倍か)。1行だけの計算では使わない
    pub ahead: *const i8,
    pub lines: usize,
}

pub trait Cpu {
    /// 小数の計算に使う型
    type V: Simd;

    /// 入力から引いてから掛ける数。符号付きの入力しか掛けられないCPUのためのもの
    const OFFSET: i32 = 0;

    /// 1回に計算できる行数
    const ROWS: usize = 6;

    /// 各行と、1パネルの重みの積和
    ///
    /// # Safety
    /// CPUがこの型の命令に対応していて、`p` が [`Panel`] のとおりで、`r.x` の各行に `p.groups * 4` バイトあり、
    /// `r.out` に `r.rows` 行ぶん書けること。`r.rows` は1から `Self::ROWS`。
    unsafe fn panel(p: Panel, r: Rows);

    /// 1回ぶんの計算が終わったときに、各スレッドで呼ぶ。
    fn finish() {}
}

#[cfg(target_arch = "x86_64")]
macro_rules! by_rows {
    ($r:expr, $f:ident($($a:expr),*)) => {
        match $r.rows {
            1 => $f::<1>($($a),*),
            2 => $f::<2>($($a),*),
            3 => $f::<3>($($a),*),
            4 => $f::<4>($($a),*),
            5 => $f::<5>($($a),*),
            _ => $f::<6>($($a),*),
        }
    };
}

pub struct Portable;

impl Cpu for Portable {
    type V = simd::Plain;

    unsafe fn panel(p: Panel, r: Rows) {
        for row in 0..r.rows {
            let mut acc = [0i32; NR];
            for g in 0..p.groups {
                // SAFETY: 呼び出し元が、この範囲を読めることを保証する。
                let (x, w) = unsafe {
                    (
                        &*r.x.add(row * r.stride + g * 4).cast::<[u8; 4]>(),
                        &*p.w.add(g * 256).cast::<[[i8; 4]; NR]>(),
                    )
                };
                for (acc, w) in acc.iter_mut().zip(w) {
                    *acc += (0..4).map(|i| i32::from(x[i]) * i32::from(w[i])).sum::<i32>();
                }
            }
            // SAFETY: 同上。
            unsafe { *r.out.add(row) = acc };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use amx::{Amx, allow_amx};
#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, AvxVnni, Vnni};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// AVX-512 VNNI
    pub struct Vnni;

    impl Cpu for Vnni {
        type V = simd::Wide;

        unsafe fn panel(p: Panel, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe { by_rows!(r, vnni(p.w, p.groups, r)) }
        }
    }

    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn vnni<const R: usize>(w: *const i8, groups: usize, r: Rows) {
        unsafe {
            let x = |row: usize, g: usize| {
                _mm512_set1_epi32(r.x.add(row * r.stride + g * 4).cast::<i32>().read_unaligned())
            };
            if R == 1 {
                // 1行だけだと足し先が4本で、前の足し算を待つことになる。偶数番と奇数番で足し先を分ける。
                let mut acc = [[_mm512_setzero_si512(); 4]; 2];
                for g in 0..groups {
                    let x = x(0, g);
                    for (c, acc) in acc[g % 2].iter_mut().enumerate() {
                        *acc =
                            _mm512_dpbusd_epi32(*acc, x, _mm512_loadu_si512(w.add(g * 256 + c * 64).cast()));
                    }
                }
                for (c, (&a, &b)) in acc[0].iter().zip(&acc[1]).enumerate() {
                    _mm512_storeu_si512(r.out.cast::<i32>().add(c * 16).cast(), _mm512_add_epi32(a, b));
                }
                return;
            }
            let mut acc = [[_mm512_setzero_si512(); 4]; R];
            let some = r.lines.div_ceil(groups);
            for g in 0..groups {
                for line in 0..some {
                    _mm_prefetch::<_MM_HINT_T1>(r.ahead.wrapping_add((g * some + line) * 64));
                }
                let w = w.add(g * 256);
                let w: [__m512i; 4] = std::array::from_fn(|c| _mm512_loadu_si512(w.add(c * 64).cast()));
                for (row, acc) in acc.iter_mut().enumerate() {
                    let x = x(row, g);
                    for c in 0..4 {
                        acc[c] = _mm512_dpbusd_epi32(acc[c], x, w[c]);
                    }
                }
            }
            for (row, acc) in acc.iter().enumerate() {
                for (c, &acc) in acc.iter().enumerate() {
                    _mm512_storeu_si512(r.out.add(row).cast::<i32>().add(c * 16).cast(), acc);
                }
            }
        }
    }

    /// VNNIの256ビット版。AVX-512のない、最近のパソコン向けのCPUにある
    pub struct AvxVnni;

    impl Cpu for AvxVnni {
        type V = simd::Ymm;

        unsafe fn panel(p: Panel, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe { by_rows!(r, avx_vnni(p.w, p.groups, r)) }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn avx_vnni<const R: usize>(w: *const i8, groups: usize, r: Rows) {
        unsafe {
            let x = |row: usize, g: usize| {
                _mm256_set1_epi32(r.x.add(row * r.stride + g * 4).cast::<i32>().read_unaligned())
            };
            let load = |g: usize, c: usize| _mm256_loadu_si256(w.add(g * 256 + c * 32).cast());
            let store = |row: usize, c: usize, v| {
                _mm256_storeu_si256(r.out.add(row).cast::<i32>().add(c * 8).cast(), v);
            };
            if R == 1 {
                let mut acc = [_mm256_setzero_si256(); 8];
                for g in 0..groups {
                    let x = x(0, g);
                    for (c, acc) in acc.iter_mut().enumerate() {
                        *acc = _mm256_dpbusd_avx_epi32(*acc, x, load(g, c));
                    }
                }
                for (c, &acc) in acc.iter().enumerate() {
                    store(0, c, acc);
                }
                return;
            }
            // 足し先がレジスタに収まるように、16列ずつ計算する。
            for strip in (0..8).step_by(2) {
                let mut acc = [[_mm256_setzero_si256(); 2]; R];
                for g in 0..groups {
                    let line = strip / 2 * groups + g;
                    if line < r.lines {
                        _mm_prefetch::<_MM_HINT_T1>(r.ahead.wrapping_add(line * 64));
                    }
                    let w = [load(g, strip), load(g, strip + 1)];
                    for (row, acc) in acc.iter_mut().enumerate() {
                        let x = x(row, g);
                        for c in 0..2 {
                            acc[c] = _mm256_dpbusd_avx_epi32(acc[c], x, w[c]);
                        }
                    }
                }
                for (row, acc) in acc.iter().enumerate() {
                    for (c, &acc) in acc.iter().enumerate() {
                        store(row, strip + c, acc);
                    }
                }
            }
        }
    }

    pub struct Avx2;

    impl Cpu for Avx2 {
        type V = simd::Ymm;

        const ROWS: usize = 16;

        unsafe fn panel(p: Panel, r: Rows) {
            // 重みがL1にあるうちに全部の行に使えるように、組を区切って進む。
            for start in (0..p.groups).step_by(BLOCK) {
                let block = start..p.groups.min(start + BLOCK);
                for row in 0..r.rows {
                    // SAFETY: 呼び出し元の約束をそのまま渡す。
                    unsafe {
                        // 次の重みを、行ごとに少しずつ呼び込む。
                        let each = r.lines.div_ceil(p.groups.div_ceil(BLOCK) * r.rows);
                        let from = (start / BLOCK * r.rows + row) * each;
                        for line in from..from + each {
                            _mm_prefetch::<_MM_HINT_T1>(r.ahead.wrapping_add(line * 64));
                        }
                        avx2(p, block.clone(), r.x.add(row * r.stride), r.out.add(row).cast())
                    }
                }
            }
        }
    }

    /// 一度に進む組の数。重みは16 KB
    const BLOCK: usize = 64;

    /// 8ビットのマスクから、立っている位置を前に詰めた並び
    static PICK: [[u32; 8]; 256] = {
        let mut pick = [[0; 8]; 256];
        let mut mask = 0;
        while mask < 256 {
            let (mut bit, mut n) = (0, 0);
            while bit < 8 {
                if mask >> bit & 1 == 1 {
                    pick[mask][n] = bit;
                    n += 1;
                }
                bit += 1;
            }
            mask += 1;
        }
        pick
    };

    /// 2つの積の和が16ビットで頭打ちになる `vpmaddubsw` を、頭打ちにならない範囲で使う。
    ///
    /// 入力と重みの大きさから、頭打ちになりうる組だけを選び、入力を半分ずつに分けて2回掛ける。半分の入力は128以下、
    /// 重み2つの大きさの和は254以下なので、かならず16ビットに収まる。
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn avx2(p: Panel, block: std::ops::Range<usize>, x: *const u8, out: *mut i32) {
        /// 入力をまとめて調べる単位。1レジスタ分
        const STEP: usize = 8;
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_si256(); 8];
            // 組の番号は、レジスタが足りないので、配列を通して渡す。
            let add = |acc: &mut [__m256i; 8], x: i32, w: *const i8| {
                let x = _mm256_set1_epi32(x);
                for (c, acc) in acc.iter_mut().enumerate() {
                    let pairs = _mm256_maddubs_epi16(x, _mm256_loadu_si256(w.add(c * 32).cast()));
                    *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
                }
            };
            let (mut again, mut places, mut count) = ([0i32; BLOCK + STEP], [0i32; BLOCK + STEP], 0);
            for start in block.clone().step_by(STEP) {
                let n = STEP.min(block.end - start);
                let v = if n == STEP {
                    _mm256_loadu_si256(x.add(start * 4).cast())
                } else {
                    let mut part = [0u8; STEP * 4];
                    x.add(start * 4).copy_to_nonoverlapping(part.as_mut_ptr(), n * 4);
                    _mm256_loadu_si256(part.as_ptr().cast())
                };
                let top = _mm256_max_epu8(v, _mm256_srli_epi32::<16>(v));
                let top = _mm256_max_epu8(top, _mm256_srli_epi32::<8>(top));
                let top = _mm256_and_si256(top, _mm256_set1_epi32(255));
                let peaks = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.peaks.add(start).cast()));
                let over = _mm256_cmpgt_epi32(_mm256_madd_epi16(top, peaks), _mm256_set1_epi32(32767));
                let half = _mm256_and_si256(_mm256_srli_epi16::<1>(v), _mm256_set1_epi8(127));
                let first = _mm256_sub_epi8(v, _mm256_and_si256(half, over));

                let mask = _mm256_movemask_ps(_mm256_castsi256_ps(over)) as usize;
                let pick = _mm256_loadu_si256(PICK[mask].as_ptr().cast());
                let place = _mm256_add_epi32(pick, _mm256_set1_epi32(start as i32));
                let to = |v: &mut [i32; BLOCK + STEP]| v.as_mut_ptr().add(count).cast();
                _mm256_storeu_si256(to(&mut again), _mm256_permutevar8x32_epi32(half, pick));
                _mm256_storeu_si256(to(&mut places), place);
                count += mask.count_ones() as usize;

                let mut firsts = [0i32; STEP];
                _mm256_storeu_si256(firsts.as_mut_ptr().cast(), first);
                for (g, &x) in firsts[..n].iter().enumerate() {
                    let w = p.w.add((start + g) * 256);
                    for line in 0..4 {
                        // まだ使わない重みの場所なので、領域の外を指してもよい。
                        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(2048 + line * 64));
                    }
                    add(&mut acc, x, w);
                }
            }
            for (&x, &g) in again[..count].iter().zip(&places) {
                add(&mut acc, x, p.w.add(g as usize * 256));
            }
            if block.start > 0 {
                for (c, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm256_add_epi32(*acc, _mm256_loadu_si256(out.add(c * 8).cast()));
                }
            }
            for (c, &acc) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.add(c * 8).cast(), acc);
            }
        }
    }
}

/// 重みの1組について、[`Panel::peaks`] の値を求める。
pub fn peak(w: &[i8; 256]) -> u8 {
    let pair = |w: &[i8; 2]| w[0].unsigned_abs() + w[1].unsigned_abs();
    w.as_chunks().0.iter().map(pair).max().unwrap_or(0)
}

#[cfg(target_arch = "aarch64")]
pub use arm::{Dot, Mmla};

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// 一度に進む入力の組の数。この間の重みは16 KBで、L1に収まる。列を分けて何度か読み直すため
    const BLOCK: usize = 64;

    /// NEONのsdot(ARMv8.2以降)
    pub struct Dot;

    impl Cpu for Dot {
        type V = simd::Neon;

        const OFFSET: i32 = 128;
        const ROWS: usize = 4;

        unsafe fn panel(p: Panel, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe {
                match r.rows {
                    1 => one(p.w, p.groups, r.x, r.out.cast()),
                    2 => dots::<2>(p.w, p.groups, r),
                    3 => dots::<3>(p.w, p.groups, r),
                    _ => dots::<4>(p.w, p.groups, r),
                }
            }
        }
    }

    /// i8mmのsmmla(ARMv8.6以降)。2行×2列をまとめて掛ける
    pub struct Mmla;

    impl Cpu for Mmla {
        type V = simd::Neon;

        const OFFSET: i32 = 128;
        const ROWS: usize = 8;

        unsafe fn panel(p: Panel, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe {
                match r.rows {
                    1 => one(p.w, p.groups, r.x, r.out.cast()),
                    2 => pairs::<1>(p.w, p.groups, r),
                    3 | 4 => pairs::<2>(p.w, p.groups, r),
                    5 | 6 => pairs::<3>(p.w, p.groups, r),
                    _ => pairs::<4>(p.w, p.groups, r),
                }
            }
        }
    }

    // vdotq_s32とvmmlaq_s32は、安定版のRustではまだ使えない。
    macro_rules! int8 {
        ($name:literal, $acc:expr, $w:expr, $x:expr) => {
            asm!(concat!($name, " {0:v}.4s, {1:v}.16b, {2:v}.16b"), inout(vreg) $acc, in(vreg) $w, in(vreg) $x,
                options(pure, nomem, nostack, preserves_flags))
        };
    }

    /// 1行だけのとき。重みを並んだ順に1回だけ読む。
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn one(w: *const i8, groups: usize, x: *const u8, out: *mut i32) {
        unsafe {
            let mut acc = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let x = vdupq_n_u32(x.add(g * 4).cast::<u32>().read_unaligned() ^ 0x8080_8080);
                for (c, acc) in acc.iter_mut().enumerate() {
                    int8!("sdot", *acc, vld1q_s8(w.add(g * 256 + c * 16)), x);
                }
            }
            for (c, &acc) in acc.iter().enumerate() {
                vst1q_s32(out.add(c * 4), acc);
            }
        }
    }

    /// これから使う重みを、`parts` 回に分けて呼び込むうちの `part` 回目
    #[inline(always)]
    unsafe fn fetch(r: &Rows, part: usize, parts: usize) {
        let each = r.lines.div_ceil(parts);
        for line in part * each..(part + 1) * each {
            let at = r.ahead.wrapping_add(line * 64);
            // SAFETY: 呼び込みは、読めない場所を指しても何も起きない。
            unsafe { asm!("prfm pldl2keep, [{}]", in(reg) at, options(nostack, preserves_flags, readonly)) };
        }
    }

    /// 16列ずつ、数行をまとめて掛ける。足し先がレジスタに収まり、重みを読む回数が行数分の1になる。
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dots<const R: usize>(w: *const i8, groups: usize, r: Rows) {
        unsafe {
            let out: *mut i32 = r.out.cast();
            out.write_bytes(0, R * NR);
            for start in (0..groups).step_by(BLOCK) {
                let n = BLOCK.min(groups - start);
                let mut x = [[0u32; R]; BLOCK];
                for (g, x) in x[..n].iter_mut().enumerate() {
                    for (row, x) in x.iter_mut().enumerate() {
                        *x = r.x.add(row * r.stride + (start + g) * 4).cast::<u32>().read_unaligned()
                            ^ 0x8080_8080;
                    }
                }
                for strip in 0..4 {
                    fetch(&r, start / BLOCK * 4 + strip, groups.div_ceil(BLOCK) * 4);
                    let w = w.add(start * 256 + strip * 64);
                    let out = out.add(strip * 16);
                    let mut acc = [[vdupq_n_s32(0); 4]; R];
                    for (g, x) in x[..n].iter().enumerate() {
                        let mut line = [vdupq_n_s8(0); 4];
                        for (c, line) in line.iter_mut().enumerate() {
                            *line = vld1q_s8(w.add(g * 256 + c * 16));
                        }
                        for (acc, x) in acc.iter_mut().zip(x) {
                            let x = vld1q_dup_u32(x);
                            for (acc, &w) in acc.iter_mut().zip(&line) {
                                int8!("sdot", *acc, w, x);
                            }
                        }
                    }
                    for (row, acc) in acc.iter().enumerate() {
                        for (c, &acc) in acc.iter().enumerate() {
                            let out = out.add(row * NR + c * 4);
                            vst1q_s32(out, vaddq_s32(vld1q_s32(out), acc));
                        }
                    }
                }
            }
        }
    }

    /// 8列ずつ、2行を1組にして `P` 組をまとめて掛ける。行が奇数なら、最後の行を2回使う。
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn pairs<const P: usize>(w: *const i8, groups: usize, r: Rows) {
        unsafe {
            let out: *mut i32 = r.out.cast();
            out.write_bytes(0, r.rows * NR);
            for start in (0..groups).step_by(BLOCK) {
                let n = BLOCK.min(groups - start);
                // 入力8個ずつを、2行ぶん並べる。
                let mut x = [[[0u32; 4]; P]; BLOCK / 2];
                for g in 0..n {
                    for row in 0..P * 2 {
                        let from = r.x.add(row.min(r.rows - 1) * r.stride + (start + g) * 4);
                        x[g / 2][row / 2][row % 2 * 2 + g % 2] =
                            from.cast::<u32>().read_unaligned() ^ 0x8080_8080;
                    }
                }
                for strip in 0..8 {
                    fetch(&r, start / BLOCK * 8 + strip, groups.div_ceil(BLOCK) * 8);
                    let w = w.add(start * 256 + strip * 32);
                    let out = out.add(strip * 8);
                    let mut acc = [[vdupq_n_s32(0); 4]; P];
                    for (g, x) in x[..n.div_ceil(2)].iter().enumerate() {
                        // 重みは入力4個ずつなので、2組を合わせて8個ずつにする。
                        let w = w.add(g * 512);
                        let mut line = [vdupq_n_s8(0); 4];
                        for c in 0..2 {
                            let a = vreinterpretq_s32_s8(vld1q_s8(w.add(c * 16)));
                            let b = if g * 2 + 1 < n {
                                vreinterpretq_s32_s8(vld1q_s8(w.add(256 + c * 16)))
                            } else {
                                vdupq_n_s32(0)
                            };
                            line[c * 2] = vreinterpretq_s8_s32(vzip1q_s32(a, b));
                            line[c * 2 + 1] = vreinterpretq_s8_s32(vzip2q_s32(a, b));
                        }
                        for (acc, x) in acc.iter_mut().zip(x) {
                            let x = vld1q_u32(x.as_ptr());
                            for (acc, &w) in acc.iter_mut().zip(&line) {
                                int8!("smmla", *acc, x, w);
                            }
                        }
                    }
                    for (pair, acc) in acc.iter().enumerate() {
                        for c in 0..2 {
                            let (a, b) =
                                (vreinterpretq_s64_s32(acc[c * 2]), vreinterpretq_s64_s32(acc[c * 2 + 1]));
                            for (half, v) in [vzip1q_s64(a, b), vzip2q_s64(a, b)].into_iter().enumerate() {
                                if pair * 2 + half < r.rows {
                                    let out = out.add((pair * 2 + half) * NR + c * 4);
                                    vst1q_s32(out, vaddq_s32(vld1q_s32(out), vreinterpretq_s32_s64(v)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod amx {
    use super::*;
    use std::arch::asm;
    use std::cell::Cell;

    /// AMX。16行をまとめて掛ける。行が少ないときは、AVX-512 VNNIのほうが速い
    pub struct Amx;

    /// これより少ない行は、AVX-512 VNNIで計算する
    const MIN: usize = 4;

    /// AMXがあれば、使う許可をOSからもらう。もらえたらtrue
    pub fn allow_amx() -> bool {
        let leaf = std::arch::x86_64::__cpuid_count(7, 0);
        if leaf.edx >> 24 & 3 != 3 {
            return false;
        }
        let result: i64;
        // SAFETY: arch_prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA)。このプロセスにタイルの保存場所を認めるだけ。
        unsafe {
            asm!("syscall", inlateout("rax") 158i64 => result, in("rdi") 0x1023, in("rsi") 18,
                 out("rcx") _, out("r11") _, options(nostack));
        }
        result == 0
    }

    #[repr(C, align(64))]
    struct Config {
        palette: u8,
        start: u8,
        reserved: [u8; 14],
        bytes: [u16; 16],
        rows: [u8; 16],
    }

    thread_local! {
        /// いまのスレッドのタイルに設定した行数。0は未設定
        static ROWS_SET: Cell<usize> = const { Cell::new(0) };
    }

    impl Cpu for Amx {
        type V = simd::Wide;

        const ROWS: usize = 16;

        unsafe fn panel(p: Panel, r: Rows) {
            if r.rows < MIN || !p.groups.is_multiple_of(16) {
                let mut row = 0;
                while row < r.rows {
                    let rows = (r.rows - row).min(Vnni::ROWS);
                    // SAFETY: 呼び出し元の約束の範囲を、数行ずつに分けただけ。
                    unsafe {
                        let part = Rows { x: r.x.add(row * r.stride), out: r.out.add(row), rows, ..r };
                        Vnni::panel(p, part);
                    }
                    row += rows;
                }
                return;
            }
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe { tiles(p.w, p.groups, r) }
        }

        fn finish() {
            if ROWS_SET.replace(0) != 0 {
                // SAFETY: タイルを空にするだけ。
                unsafe { asm!("tilerelease", options(nostack, nomem)) };
            }
        }
    }

    unsafe fn tiles(w: *const i8, groups: usize, r: Rows) {
        // 0から3番が16列ずつの合計、4番が入力、5番が重み。
        if ROWS_SET.replace(r.rows) != r.rows {
            let mut c = Config { palette: 1, start: 0, reserved: [0; 14], bytes: [0; 16], rows: [0; 16] };
            c.bytes[..6].fill(64);
            c.rows[..5].fill(r.rows as u8);
            c.rows[5] = 16;
            // SAFETY: 正しい形の設定を読ませるだけ。
            unsafe { asm!("ldtilecfg [{}]", in(reg) &c, options(nostack, readonly)) };
        }
        // SAFETY: 読むのは重み `groups * 256` バイトと入力の各行、書くのは出力の `r.rows` 行だけ。
        unsafe {
            asm!(
                "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                "2:",
                "tileloadd tmm4, [{x} + {stride}]",
                "tileloadd tmm5, [{w} + {pitch}]",
                "tdpbusd tmm0, tmm4, tmm5",
                "tileloadd tmm5, [{w} + {pitch} + 64]",
                "tdpbusd tmm1, tmm4, tmm5",
                "tileloadd tmm5, [{w} + {pitch} + 128]",
                "tdpbusd tmm2, tmm4, tmm5",
                "tileloadd tmm5, [{w} + {pitch} + 192]",
                "tdpbusd tmm3, tmm4, tmm5",
                "add {x}, 64",
                "add {w}, 4096",
                "dec {n}",
                "jnz 2b",
                "tilestored [{out} + {pitch}], tmm0",
                "tilestored [{out} + {pitch} + 64], tmm1",
                "tilestored [{out} + {pitch} + 128], tmm2",
                "tilestored [{out} + {pitch} + 192], tmm3",
                x = inout(reg) r.x => _, w = inout(reg) w => _, n = inout(reg) groups / 16 => _,
                stride = in(reg) r.stride, pitch = in(reg) 256usize, out = in(reg) r.out,
                options(nostack),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Level;

    fn check<C: Cpu>(name: &str) {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        // 端の値だけの場合は、途中の計算がいちばん大きくなる。
        for extreme in [true, false] {
            for groups in [1, 2, 7, 16, 32, 33, 515] {
                for rows in 1..=C::ROWS {
                    let stride = groups * 4 + 3;
                    let x: Vec<u8> =
                        (0..rows * stride)
                            .map(|_| {
                                if extreme {
                                    [0, 255, 127, 128][random() as usize % 4]
                                } else {
                                    random() as u8
                                }
                            })
                            .collect();
                    let w: Vec<i8> = (0..groups * 256)
                        .map(|_| {
                            if extreme { [-127, 127][random() as usize % 2] } else { (random() % 255) as i8 }
                        })
                        .map(|w| w.max(-127))
                        .collect();
                    let mut peaks: Vec<u8> = w.as_chunks().0.iter().map(peak).collect();
                    peaks.resize(groups.next_multiple_of(8), 0);
                    let panel = Panel { w: w.as_ptr(), groups, peaks: peaks.as_ptr() };
                    let mut out = [[0; NR]; ROWS];
                    // SAFETY: 大きさは合っていて、呼び出し元が命令への対応を確かめた。
                    unsafe {
                        C::panel(
                            panel,
                            Rows {
                                x: x.as_ptr(),
                                stride,
                                rows,
                                out: out.as_mut_ptr(),
                                ahead: w.as_ptr(),
                                lines: groups,
                            },
                        )
                    };
                    C::finish();
                    for row in 0..rows {
                        for o in 0..NR {
                            let want: i32 = (0..groups * 4)
                                .map(|i| {
                                    (i32::from(x[row * stride + i]) - C::OFFSET)
                                        * i32::from(w[i / 4 * 256 + o * 4 + i % 4])
                                })
                                .sum();
                            assert_eq!(out[row][o], want, "{name} {groups}組 {rows}行 {row}行目 {o}列");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_kernel_is_exact() {
        for level in Level::all() {
            match level {
                Level::Portable => check::<Portable>("Portable"),
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => check::<Avx2>("Avx2"),
                #[cfg(target_arch = "x86_64")]
                Level::AvxVnni => check::<AvxVnni>("AvxVnni"),
                #[cfg(target_arch = "x86_64")]
                Level::Vnni => check::<Vnni>("Vnni"),
                #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
                Level::Amx => check::<Amx>("Amx"),
                #[cfg(target_arch = "aarch64")]
                Level::Dot => check::<Dot>("Dot"),
                #[cfg(target_arch = "aarch64")]
                Level::Mmla => check::<Mmla>("Mmla"),
            }
        }
    }
}
