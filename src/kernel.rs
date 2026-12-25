//! 8ビット整数の行列積。CPUごとの命令は、ここだけで使う。
//!
//! 重みは、出力64列ごとの「パネル」に分けて、計算する順に並べてある。パネルの中は、入力4個ぶんの重み
//! (64列×4個 = 256バイト)が、入力の順に並ぶ。

/// パネルの列数
pub const NR: usize = 64;
/// 1回に計算できる行数の上限
pub const ROWS: usize = 6;

/// `ROWS` 行までの入力と、出力の置き場
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *const u8,
    /// 次の行までのバイト数
    pub stride: usize,
    pub rows: usize,
    pub out: *mut [i32; NR],
}

pub trait Cpu {
    /// 入力から引いてから掛ける数。符号付きの入力しか掛けられないCPUのためのもの
    const OFFSET: i32 = 0;

    /// 各行と、1パネルの重みの積和
    ///
    /// # Safety
    /// CPUがこの型の命令に対応していて、`w` に `groups * 256` バイト、`r.x` の各行に `groups * 4` バイトあり、
    /// `r.out` に `r.rows` 行ぶん書けること。`r.rows` は1から `ROWS`。
    unsafe fn panel(w: *const i8, groups: usize, r: Rows);
}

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
    unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
        for row in 0..r.rows {
            let mut acc = [0i32; NR];
            for g in 0..groups {
                // SAFETY: 呼び出し元が、この範囲を読めることを保証する。
                let (x, w) = unsafe {
                    (&*r.x.add(row * r.stride + g * 4).cast::<[u8; 4]>(), &*w.add(g * 256).cast::<[[i8; 4]; NR]>())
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

#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Vnni};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// AVX-512 VNNI
    pub struct Vnni;

    impl Cpu for Vnni {
        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe { by_rows!(r, vnni(w, groups, r)) }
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
                for g in (0..groups & !1).step_by(2) {
                    let (a, b) = (x(0, g), x(0, g + 1));
                    let w = w.add(g * 256);
                    _mm_prefetch::<_MM_HINT_T0>(w.add(1024));
                    _mm_prefetch::<_MM_HINT_T0>(w.add(1088));
                    _mm_prefetch::<_MM_HINT_T0>(w.add(1152));
                    _mm_prefetch::<_MM_HINT_T0>(w.add(1216));
                    for c in 0..4 {
                        acc[0][c] = _mm512_dpbusd_epi32(acc[0][c], a, _mm512_loadu_si512(w.add(c * 64).cast()));
                        acc[1][c] =
                            _mm512_dpbusd_epi32(acc[1][c], b, _mm512_loadu_si512(w.add(256 + c * 64).cast()));
                    }
                }
                if groups % 2 == 1 {
                    let (a, w) = (x(0, groups - 1), w.add((groups - 1) * 256));
                    for c in 0..4 {
                        acc[0][c] = _mm512_dpbusd_epi32(acc[0][c], a, _mm512_loadu_si512(w.add(c * 64).cast()));
                    }
                }
                for c in 0..4 {
                    let sum = _mm512_add_epi32(acc[0][c], acc[1][c]);
                    _mm512_storeu_si512(r.out.cast::<i32>().add(c * 16).cast(), sum);
                }
                return;
            }
            let mut acc = [[_mm512_setzero_si512(); 4]; R];
            for g in 0..groups {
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

    pub struct Avx2;

    impl Cpu for Avx2 {
        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            for row in 0..r.rows {
                for half in 0..2 {
                    // SAFETY: 呼び出し元の約束の範囲を、32列ずつに分けただけ。
                    unsafe {
                        let out = r.out.add(row).cast::<i32>().add(half * 32);
                        avx2(w.add(half * 128), groups, r.x.add(row * r.stride), out);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2(w: *const i8, groups: usize, x: *const u8, out: *mut i32) {
        unsafe {
            let (low, ones) = (_mm256_set1_epi8(127), _mm256_set1_epi16(1));
            let mut acc = [_mm256_setzero_si256(); 4];
            for g in 0..groups {
                let x = _mm256_set1_epi32(x.add(g * 4).cast::<i32>().read_unaligned());
                // vpmaddubswは16ビットで頭打ちになるので、入力を下の7ビットと、いちばん上の1ビットに分けて掛ける。
                let (a, b) = (_mm256_and_si256(x, low), _mm256_andnot_si256(low, x));
                for (c, acc) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(w.add(g * 256 + c * 32).cast());
                    let a = _mm256_madd_epi16(_mm256_maddubs_epi16(a, w), ones);
                    let b = _mm256_madd_epi16(_mm256_maddubs_epi16(b, w), ones);
                    *acc = _mm256_add_epi32(*acc, _mm256_add_epi32(a, b));
                }
            }
            for (c, &acc) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.add(c * 8).cast(), acc);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub use arm::Dot;

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    /// NEONのsdot(ARMv8.2以降)
    pub struct Dot;

    impl Cpu for Dot {
        const OFFSET: i32 = 128;

        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            for row in 0..r.rows {
                // SAFETY: 呼び出し元の約束をそのまま渡す。
                unsafe { dot(w, groups, r.x.add(row * r.stride), r.out.add(row).cast()) }
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot(w: *const i8, groups: usize, x: *const u8, out: *mut i32) {
        unsafe {
            let mut acc = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let x = vdupq_n_u32(x.add(g * 4).cast::<u32>().read_unaligned() ^ 0x8080_8080);
                for (c, acc) in acc.iter_mut().enumerate() {
                    let w = vld1q_s8(w.add(g * 256 + c * 16));
                    // vdotq_s32は、安定版のRustではまだ使えない。
                    std::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) *acc, in(vreg) w, in(vreg) x,
                        options(pure, nomem, nostack, preserves_flags));
                }
            }
            for (c, &acc) in acc.iter().enumerate() {
                vst1q_s32(out.add(c * 4), acc);
            }
        }
    }
}
