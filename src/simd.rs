//! 32ビット小数16個をまとめて扱う型。計算の書き方は1つで済ませ、CPUごとの命令の違いはここに閉じ込める。
//!
//! 自動でのベクトル化に任せると、GELUや量子化が1個ずつの計算のまま残ることがあったので、命令を直接書いている。

/// まとめて扱う数
pub const L: usize = 16;

/// # Safety
/// どの関数も、CPUがその型の命令に対応しているときだけ呼べる。ポインタは、L個ぶん読み書きできること。
pub unsafe trait Simd: Copy {
    /// L個に使うレジスタの数
    const REGISTERS: usize;

    unsafe fn splat(v: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn load_i32(p: *const i32) -> Self;
    unsafe fn store(self, p: *mut f32);
    /// 0から255の整数になっている値を、u8で書く。
    unsafe fn store_u8(self, p: *mut u8);
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    unsafe fn min(self, o: Self) -> Self;
    unsafe fn max(self, o: Self) -> Self;
    /// `self * a + b`
    unsafe fn fma(self, a: Self, b: Self) -> Self;
    /// いちばん近い整数。ちょうど真ん中なら偶数
    unsafe fn round(self) -> Self;
    /// 整数になっている値nから、2のn乗。nは-126から127
    unsafe fn exp2(self) -> Self;

    /// 16本それぞれの合計を、順に並べたもの
    #[inline(always)]
    unsafe fn sums(v: [Self; L]) -> Self {
        let mut out = [0.0; L];
        for i in 0..L {
            out[i] = unsafe { v[i].sum() };
        }
        unsafe { Self::load(out.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn array(self) -> [f32; L] {
        let mut out = [0.0; L];
        unsafe { self.store(out.as_mut_ptr()) };
        out
    }

    /// いちばん小さい値
    #[inline(always)]
    unsafe fn least(self) -> f32 {
        // 順に1つずつ比べると、比較の待ち時間が16回ぶんかかる。半分ずつ比べれば4回で済む。
        let mut v = unsafe { self.array() };
        for n in [8, 4, 2, 1] {
            for i in 0..n {
                v[i] = if v[i] < v[i + n] { v[i] } else { v[i + n] };
            }
        }
        v[0]
    }

    /// いちばん大きい値
    #[inline(always)]
    unsafe fn most(self) -> f32 {
        unsafe { -Self::splat(0.0).sub(self).least() }
    }

    /// 全部の合計
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        let v = unsafe { self.array() };
        let mut s = 0.0;
        for i in 0..L / 4 {
            s += v[i] + v[i + 4] + (v[i + 8] + v[i + 12]);
        }
        s
    }
}

macro_rules! each {
    ($a:expr, $b:expr, $f:expr) => {{
        let (a, b, mut out) = ($a.0, $b.0, [0.0f32; L]);
        for i in 0..L {
            out[i] = $f(a[i], b[i]);
        }
        Self(out)
    }};
}

#[derive(Clone, Copy)]
pub struct Plain([f32; L]);

// SAFETY: 特別な命令を使わない。
unsafe impl Simd for Plain {
    const REGISTERS: usize = 4;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Plain([v; L])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Plain(unsafe { p.cast::<[f32; L]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn load_i32(p: *const i32) -> Self {
        Plain(unsafe { p.cast::<[i32; L]>().read_unaligned() }.map(|v| v as f32))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { p.cast::<[f32; L]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    unsafe fn store_u8(self, p: *mut u8) {
        unsafe { p.cast::<[u8; L]>().write_unaligned(self.0.map(|v| v as u8)) }
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        each!(self, o, |a, b| a + b)
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        each!(self, o, |a, b| a - b)
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        each!(self, o, |a, b| a * b)
    }
    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        each!(self, o, |a, b| a / b)
    }
    #[inline(always)]
    unsafe fn min(self, o: Self) -> Self {
        each!(self, o, |a: f32, b: f32| if a < b { a } else { b })
    }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self {
        each!(self, o, |a: f32, b: f32| if a > b { a } else { b })
    }
    #[inline(always)]
    unsafe fn fma(self, a: Self, b: Self) -> Self {
        // FMAのないCPUでは、f32::mul_addはとても遅い。
        unsafe { self.mul(a).add(b) }
    }
    #[inline(always)]
    unsafe fn round(self) -> Self {
        Plain(self.0.map(f32::round_ties_even))
    }
    #[inline(always)]
    unsafe fn exp2(self) -> Self {
        Plain(self.0.map(|n| f32::from_bits(((n as i32 + 127) as u32) << 23)))
    }
}

/// 1つの命令で済む2項の計算を、レジスタの数だけ並べる。
#[allow(unused_macros)]
macro_rules! binary {
    ($($name:ident = $op:ident;)*) => {
        $(#[inline(always)]
        unsafe fn $name(self, o: Self) -> Self {
            let (mut a, b) = (self.0, o.0);
            let mut i = 0;
            while i < a.len() {
                a[i] = unsafe { $op(a[i], b[i]) };
                i += 1;
            }
            Self(a)
        })*
    };
}

#[cfg(target_arch = "x86_64")]
pub use x86::{Wide, Ymm};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// AVX-512(F、BW、DQ、VL)
    #[derive(Clone, Copy)]
    pub struct Wide([__m512; 1]);

    // SAFETY: 命令への対応は、呼び出し元が保証する。
    unsafe impl Simd for Wide {
        const REGISTERS: usize = 1;

        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Wide([unsafe { _mm512_set1_ps(v) }])
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Wide([unsafe { _mm512_loadu_ps(p) }])
        }
        #[inline(always)]
        unsafe fn load_i32(p: *const i32) -> Self {
            Wide([unsafe { _mm512_cvtepi32_ps(_mm512_loadu_si512(p.cast())) }])
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm512_storeu_ps(p, self.0[0]) }
        }
        #[inline(always)]
        unsafe fn store_u8(self, p: *mut u8) {
            unsafe { _mm_storeu_si128(p.cast(), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(self.0[0]))) }
        }
        binary! {
            add = _mm512_add_ps;
            sub = _mm512_sub_ps;
            mul = _mm512_mul_ps;
            div = _mm512_div_ps;
            min = _mm512_min_ps;
            max = _mm512_max_ps;
        }
        #[inline(always)]
        unsafe fn fma(self, a: Self, b: Self) -> Self {
            Wide([unsafe { _mm512_fmadd_ps(self.0[0], a.0[0], b.0[0]) }])
        }
        #[inline(always)]
        unsafe fn round(self) -> Self {
            Wide([unsafe {
                _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0[0])
            }])
        }
        #[inline(always)]
        unsafe fn exp2(self) -> Self {
            unsafe {
                let n = _mm512_add_epi32(_mm512_cvttps_epi32(self.0[0]), _mm512_set1_epi32(127));
                Wide([_mm512_castsi512_ps(_mm512_slli_epi32::<23>(n))])
            }
        }
        #[inline(always)]
        unsafe fn least(self) -> f32 {
            unsafe { _mm512_reduce_min_ps(self.0[0]) }
        }
        #[inline(always)]
        unsafe fn most(self) -> f32 {
            unsafe { _mm512_reduce_max_ps(self.0[0]) }
        }
        #[inline(always)]
        unsafe fn sums(v: [Self; L]) -> Self {
            // 隣どうしを足して本数を半分にする。4回で1本になる。
            macro_rules! fold {
                ($v:ident, $n:literal, |$a:ident, $b:ident| $lo:expr, $hi:expr) => {{
                    let mut out = [$v[0]; $n];
                    let mut i = 0;
                    while i < $n {
                        let ($a, $b) = ($v[2 * i], $v[2 * i + 1]);
                        out[i] = _mm512_add_ps($lo, $hi);
                        i += 1;
                    }
                    out
                }};
            }
            unsafe {
                // 1、2回目は128ビットの枠の中で、3、4回目は枠ごと入れ替えて足す。
                let v = [
                    v[0].0[0], v[1].0[0], v[2].0[0], v[3].0[0], v[4].0[0], v[5].0[0], v[6].0[0], v[7].0[0],
                    v[8].0[0], v[9].0[0], v[10].0[0], v[11].0[0], v[12].0[0], v[13].0[0], v[14].0[0],
                    v[15].0[0],
                ];
                let v = fold!(v, 8, |a, b| _mm512_shuffle_ps::<0x88>(a, b), _mm512_shuffle_ps::<0xdd>(a, b));
                let v = fold!(v, 4, |a, b| _mm512_shuffle_ps::<0x88>(a, b), _mm512_shuffle_ps::<0xdd>(a, b));
                let v = fold!(
                    v,
                    2,
                    |a, b| _mm512_shuffle_f32x4::<0x88>(a, b),
                    _mm512_shuffle_f32x4::<0xdd>(a, b)
                );
                let v = fold!(
                    v,
                    1,
                    |a, b| _mm512_shuffle_f32x4::<0x88>(a, b),
                    _mm512_shuffle_f32x4::<0xdd>(a, b)
                );
                Wide(v)
            }
        }
    }

    /// AVX2とFMA
    #[derive(Clone, Copy)]
    pub struct Ymm([__m256; 2]);

    // SAFETY: 同上。
    unsafe impl Simd for Ymm {
        const REGISTERS: usize = 2;

        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Ymm([unsafe { _mm256_set1_ps(v) }; 2])
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { Ymm([_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))]) }
        }
        #[inline(always)]
        unsafe fn load_i32(p: *const i32) -> Self {
            unsafe {
                let (a, b) = (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(8).cast()));
                Ymm([_mm256_cvtepi32_ps(a), _mm256_cvtepi32_ps(b)])
            }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe {
                _mm256_storeu_ps(p, self.0[0]);
                _mm256_storeu_ps(p.add(8), self.0[1]);
            }
        }
        #[inline(always)]
        unsafe fn store_u8(self, p: *mut u8) {
            unsafe {
                let v = _mm256_packs_epi32(_mm256_cvttps_epi32(self.0[0]), _mm256_cvttps_epi32(self.0[1]));
                let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
                let v = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                _mm_storeu_si128(p.cast(), v);
            }
        }
        binary! {
            add = _mm256_add_ps;
            sub = _mm256_sub_ps;
            mul = _mm256_mul_ps;
            div = _mm256_div_ps;
            min = _mm256_min_ps;
            max = _mm256_max_ps;
        }
        #[inline(always)]
        unsafe fn fma(self, a: Self, b: Self) -> Self {
            unsafe {
                Ymm([_mm256_fmadd_ps(self.0[0], a.0[0], b.0[0]), _mm256_fmadd_ps(self.0[1], a.0[1], b.0[1])])
            }
        }
        #[inline(always)]
        unsafe fn round(self) -> Self {
            const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
            unsafe { Ymm([_mm256_round_ps::<NEAREST>(self.0[0]), _mm256_round_ps::<NEAREST>(self.0[1])]) }
        }
        #[inline(always)]
        unsafe fn exp2(self) -> Self {
            unsafe {
                let bias = _mm256_set1_epi32(127);
                let a = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(self.0[0]), bias));
                let b = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(self.0[1]), bias));
                Ymm([_mm256_castsi256_ps(a), _mm256_castsi256_ps(b)])
            }
        }
        #[inline(always)]
        unsafe fn sums(v: [Self; L]) -> Self {
            macro_rules! eight {
                ($at:literal) => {{
                    let mut x = [_mm256_setzero_ps(); 8];
                    let mut i = 0;
                    while i < 8 {
                        x[i] = _mm256_add_ps(v[$at + i].0[0], v[$at + i].0[1]);
                        i += 1;
                    }
                    let a = _mm256_hadd_ps(_mm256_hadd_ps(x[0], x[1]), _mm256_hadd_ps(x[2], x[3]));
                    let b = _mm256_hadd_ps(_mm256_hadd_ps(x[4], x[5]), _mm256_hadd_ps(x[6], x[7]));
                    _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(a, b), _mm256_permute2f128_ps::<0x31>(a, b))
                }};
            }
            unsafe { Ymm([eight!(0), eight!(8)]) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub use arm::Neon;

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct Neon([float32x4_t; 4]);

    macro_rules! four {
        ($i:ident => $e:expr) => {{
            let ($i, a) = (0, 0);
            let _ = a;
            let a = $e;
            let $i = 1;
            let b = $e;
            let $i = 2;
            let c = $e;
            let $i = 3;
            Neon([a, b, c, $e])
        }};
    }

    // SAFETY: NEONは、64ビットのArmでいつも使える。
    unsafe impl Simd for Neon {
        const REGISTERS: usize = 4;

        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Neon([unsafe { vdupq_n_f32(v) }; 4])
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { four!(i => vld1q_f32(p.add(i * 4))) }
        }
        #[inline(always)]
        unsafe fn load_i32(p: *const i32) -> Self {
            unsafe { four!(i => vcvtq_f32_s32(vld1q_s32(p.add(i * 4)))) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            for (i, v) in self.0.into_iter().enumerate() {
                unsafe { vst1q_f32(p.add(i * 4), v) };
            }
        }
        #[inline(always)]
        unsafe fn store_u8(self, p: *mut u8) {
            unsafe {
                let v = self.0;
                let a = vcombine_u16(vmovn_u32(vcvtq_u32_f32(v[0])), vmovn_u32(vcvtq_u32_f32(v[1])));
                let b = vcombine_u16(vmovn_u32(vcvtq_u32_f32(v[2])), vmovn_u32(vcvtq_u32_f32(v[3])));
                vst1q_u8(p, vcombine_u8(vmovn_u16(a), vmovn_u16(b)));
            }
        }
        binary! {
            add = vaddq_f32;
            sub = vsubq_f32;
            mul = vmulq_f32;
            div = vdivq_f32;
            min = vminq_f32;
            max = vmaxq_f32;
        }
        #[inline(always)]
        unsafe fn fma(self, a: Self, b: Self) -> Self {
            unsafe { four!(i => vfmaq_f32(b.0[i], self.0[i], a.0[i])) }
        }
        #[inline(always)]
        unsafe fn round(self) -> Self {
            unsafe { four!(i => vrndnq_f32(self.0[i])) }
        }
        #[inline(always)]
        unsafe fn exp2(self) -> Self {
            unsafe {
                four!(i => vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(self.0[i]), vdupq_n_s32(127)))))
            }
        }
        #[inline(always)]
        unsafe fn sums(v: [Self; L]) -> Self {
            macro_rules! one {
                ($i:expr) => {{
                    let v = v[$i].0;
                    vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3]))
                }};
            }
            unsafe {
                four!(i => vpaddq_f32(vpaddq_f32(one!(4 * i), one!(4 * i + 1)), vpaddq_f32(one!(4 * i + 2), one!(4 * i + 3))))
            }
        }
    }
}
