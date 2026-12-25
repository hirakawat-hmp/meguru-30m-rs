//! 8ビット整数の行列積。CPUごとの命令は、ここだけで使う。
//!
//! 重みは、出力64列ごとの「パネル」に分けて、計算する順に並べてある。パネルの中は、入力4個ぶんの重み
//! (64列×4個 = 256バイト)が、入力の順に並ぶ。

use crate::simd::{self, Simd};

/// パネルの列数
pub const NR: usize = 64;
/// 1回に計算する行数の上限。CPUごとの [`Cpu::ROWS`] は、これ以下
pub const ROWS: usize = 16;

/// 入力の数行と、出力の置き場
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *const u8,
    /// 次の行までのバイト数
    pub stride: usize,
    pub rows: usize,
    pub out: *mut [i32; NR],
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
    /// CPUがこの型の命令に対応していて、`w` に `groups * 256` バイト、`r.x` の各行に `groups * 4` バイトあり、
    /// `r.out` に `r.rows` 行ぶん書けること。`r.rows` は1から `Self::ROWS`。
    unsafe fn panel(w: *const i8, groups: usize, r: Rows);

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

    unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
        for row in 0..r.rows {
            let mut acc = [0i32; NR];
            for g in 0..groups {
                // SAFETY: 呼び出し元が、この範囲を読めることを保証する。
                let (x, w) = unsafe {
                    (
                        &*r.x.add(row * r.stride + g * 4).cast::<[u8; 4]>(),
                        &*w.add(g * 256).cast::<[[i8; 4]; NR]>(),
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
pub use x86::{Avx2, Vnni};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// AVX-512 VNNI
    pub struct Vnni;

    impl Cpu for Vnni {
        type V = simd::Wide;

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
        type V = simd::Ymm;

        const OFFSET: i32 = 128;

        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            for row in 0..r.rows {
                // SAFETY: 呼び出し元の約束をそのまま渡す。
                unsafe { avx2(w, groups, r.x.add(row * r.stride), r.out.add(row).cast()) }
            }
        }
    }

    /// 16ビットで頭打ちになる `vpmaddubsw` を、頭打ちにならない範囲で使う。
    ///
    /// 入力から128を引いて、大きさ(0から128)と符号に分け、符号は重みのほうにビット反転で付ける。大きさの上限が
    /// 半分になるので、2つの積の和は16ビットに収まる。`-w` ではなく `!w = -w - 1` を掛けた分のずれは、入力だけで
    /// 決まるので、最後にまとめて足す。重みが-128でないことは、読み込みのときに確かめている。
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(w: *const i8, groups: usize, x: *const u8, out: *mut i32) {
        /// 入力をまとめて分ける単位。1レジスタ分
        const STEP: usize = 8;
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut acc = [_mm256_setzero_si256(); 8];
            let mut fix = _mm256_setzero_si256();
            for start in (0..groups).step_by(STEP) {
                let n = STEP.min(groups - start);
                let mut part = [128u8; STEP * 4];
                x.add(start * 4).copy_to_nonoverlapping(part.as_mut_ptr(), n * 4);
                let v = _mm256_xor_si256(_mm256_loadu_si256(part.as_ptr().cast()), _mm256_set1_epi8(-128));
                let (size, minus) = (_mm256_abs_epi8(v), _mm256_cmpgt_epi8(_mm256_setzero_si256(), v));
                let less = _mm256_sad_epu8(_mm256_and_si256(size, minus), _mm256_setzero_si256());
                fix = _mm256_add_epi64(fix, less);
                let (mut sizes, mut signs) = ([0i32; STEP], [0i32; STEP]);
                _mm256_storeu_si256(sizes.as_mut_ptr().cast(), size);
                _mm256_storeu_si256(signs.as_mut_ptr().cast(), minus);
                for g in 0..n {
                    let (size, sign) = (_mm256_set1_epi32(sizes[g]), _mm256_set1_epi32(signs[g]));
                    let w = w.add((start + g) * 256);
                    for line in 0..4 {
                        // まだ使わない重みの場所なので、領域の外を指してもよい。
                        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(2048 + line * 64));
                    }
                    for (c, acc) in acc.iter_mut().enumerate() {
                        let w = _mm256_xor_si256(sign, _mm256_loadu_si256(w.add(c * 32).cast()));
                        *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(_mm256_maddubs_epi16(size, w), ones));
                    }
                }
            }
            let mut sums = [0i64; 4];
            _mm256_storeu_si256(sums.as_mut_ptr().cast(), fix);
            let fix = _mm256_set1_epi32(sums.iter().sum::<i64>() as i32);
            for (c, &acc) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.add(c * 8).cast(), _mm256_add_epi32(acc, fix));
            }
        }
    }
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

        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe {
                match r.rows {
                    1 => one(w, groups, r.x, r.out.cast()),
                    2 => dots::<2>(w, groups, r),
                    3 => dots::<3>(w, groups, r),
                    _ => dots::<4>(w, groups, r),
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

        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe {
                match r.rows {
                    1 => one(w, groups, r.x, r.out.cast()),
                    2 => pairs::<1>(w, groups, r),
                    3 | 4 => pairs::<2>(w, groups, r),
                    5 | 6 => pairs::<3>(w, groups, r),
                    _ => pairs::<4>(w, groups, r),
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

        unsafe fn panel(w: *const i8, groups: usize, r: Rows) {
            if r.rows < MIN || !groups.is_multiple_of(16) {
                let mut row = 0;
                while row < r.rows {
                    let rows = (r.rows - row).min(Vnni::ROWS);
                    // SAFETY: 呼び出し元の約束の範囲を、数行ずつに分けただけ。
                    unsafe {
                        let part = Rows { x: r.x.add(row * r.stride), out: r.out.add(row), rows, ..r };
                        Vnni::panel(w, groups, part);
                    }
                    row += rows;
                }
                return;
            }
            // SAFETY: 呼び出し元の約束をそのまま渡す。
            unsafe { tiles(w, groups, r) }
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
            for groups in [1, 2, 7, 16, 32, 33] {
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
                    let mut out = [[0; NR]; ROWS];
                    // SAFETY: 大きさは合っていて、呼び出し元が命令への対応を確かめた。
                    unsafe {
                        C::panel(
                            w.as_ptr(),
                            groups,
                            Rows { x: x.as_ptr(), stride, rows, out: out.as_mut_ptr() },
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
