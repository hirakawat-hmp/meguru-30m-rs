//! 小数の計算。長さはどれも [`L`] の倍数(呼び出し元の [`crate::model`] が確かめている)。
//!
//! どの関数も、CPUが `V` の命令に対応しているときだけ呼べる。
#![allow(clippy::excessive_precision, clippy::missing_safety_doc)]
use crate::simd::{L, Simd};

/// `x / sqrt(mean(x²) + 1e-6) * w` を求め、その最小と最大を返す。
#[inline(always)]
pub unsafe fn rms_norm<V: Simd>(x: &[f32], w: &[f32], out: &mut [f32]) -> [f32; 2] {
    assert!(x.len() == w.len() && x.len() == out.len() && x.len().is_multiple_of(L));
    unsafe {
        let mut acc = [V::splat(0.0); 4];
        for (n, c) in x.as_chunks::<L>().0.iter().enumerate() {
            let v = V::load(c.as_ptr());
            acc[n % 4] = v.fma(v, acc[n % 4]);
        }
        let sum = acc[0].add(acc[1]).add(acc[2].add(acc[3])).sum();
        let r = V::splat(1.0 / (sum / x.len() as f32 + 1e-6).sqrt());
        let mut range = Range::<V>::new();
        for i in (0..x.len()).step_by(L) {
            let v = V::load(x.as_ptr().add(i)).mul(r).mul(V::load(w.as_ptr().add(i)));
            v.store(out.as_mut_ptr().add(i));
            range.add(v);
        }
        range.get()
    }
}

/// 最小と最大。0を必ず含める(ONNXのDynamicQuantizeLinearの決まり)
#[derive(Clone, Copy)]
pub struct Range<V>(V, V);

impl<V: Simd> Range<V> {
    #[inline(always)]
    pub unsafe fn new() -> Self {
        unsafe { Range(V::splat(0.0), V::splat(0.0)) }
    }

    #[inline(always)]
    pub unsafe fn add(&mut self, v: V) {
        unsafe { *self = Range(self.0.min(v), self.1.max(v)) }
    }

    #[inline(always)]
    pub unsafe fn get(self) -> [f32; 2] {
        unsafe { [self.0.least(), self.1.most()] }
    }
}

pub fn wider(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0].min(b[0]), a[1].max(b[1])]
}

/// 量子化の幅と、0にあたる値
pub fn scale([lo, hi]: [f32; 2]) -> (f32, i32) {
    if hi == lo {
        return (1.0, 0);
    }
    let s = (hi - lo) / 255.0;
    (s, (-lo / s).round_ties_even().clamp(0.0, 255.0) as i32)
}

#[inline(always)]
pub unsafe fn quantize<V: Simd>(x: &[f32], (s, zero): (f32, i32), out: &mut [u8]) {
    assert!(x.len() == out.len() && x.len().is_multiple_of(L));
    unsafe {
        let (s, zero, lo, hi) = (V::splat(s), V::splat(zero as f32), V::splat(0.0), V::splat(255.0));
        for i in (0..x.len()).step_by(L) {
            let v = V::load(x.as_ptr().add(i)).div(s).round().add(zero);
            v.max(lo).min(hi).store_u8(out.as_mut_ptr().add(i));
        }
    }
}

/// 定数。クロージャにすると、CPU向けの命令が展開されないことがある
#[inline(always)]
unsafe fn k<V: Simd>(v: f32) -> V {
    unsafe { V::splat(v) }
}

/// GELUのtanh近似
#[inline(always)]
pub unsafe fn gelu<V: Simd>(v: V) -> V {
    unsafe {
        let t = v.mul(v.mul(v)).mul(k::<V>(0.044714998453855515)).add(v).mul(k::<V>(0.7978845834732056));
        let t = t.max(k::<V>(-9.0)).min(k::<V>(9.0));
        let q = t.mul(t);
        let p = q.fma(k::<V>(-2.76076847742355e-16), k::<V>(2.00018790482477e-13));
        let p = p.fma(q, k::<V>(-8.60467152213735e-11));
        let p = p.fma(q, k::<V>(5.12229709037114e-08));
        let p = p.fma(q, k::<V>(1.48572235717979e-05));
        let p = p.fma(q, k::<V>(6.37261928875436e-04));
        let p = p.fma(q, k::<V>(4.89352455891786e-03)).mul(t);
        let d = q.fma(k::<V>(1.19825839466702e-06), k::<V>(1.18534705686654e-04));
        let d = d.fma(q, k::<V>(2.26843463243900e-03));
        let d = d.fma(q, k::<V>(4.89352518554385e-03));
        v.mul(p.div(d).add(k::<V>(1.0))).mul(k::<V>(0.5))
    }
}

/// 0以下の値のexp。とても小さい値は、0の代わりに1e-38ほどになる
#[inline(always)]
unsafe fn exp<V: Simd>(x: V) -> V {
    unsafe {
        let x = x.max(k::<V>(-87.0));
        let n = x.mul(k::<V>(std::f32::consts::LOG2_E)).round();
        let r = n.fma(k::<V>(-0.693359375), x);
        let r = n.fma(k::<V>(2.12194440e-4), r);
        let p = r.fma(k::<V>(1.9875691500e-4), k::<V>(1.3981999507e-3));
        let p = p.fma(r, k::<V>(8.3334519073e-3));
        let p = p.fma(r, k::<V>(4.1665795894e-2));
        let p = p.fma(r, k::<V>(1.6666665459e-1));
        let p = p.fma(r, k::<V>(5.0000001201e-1));
        p.fma(r.mul(r), r).add(k::<V>(1.0)).mul(n.exp2())
    }
}

/// 先頭のn個にsoftmaxをかけ、残りを0にする。
#[inline(always)]
pub unsafe fn softmax<V: Simd>(x: &mut [f32], n: usize) {
    assert!(x.len().is_multiple_of(L));
    x[n..].fill(f32::NEG_INFINITY);
    unsafe {
        let p = x.as_mut_ptr();
        let mut top = V::splat(f32::NEG_INFINITY);
        for i in (0..x.len()).step_by(L) {
            top = top.max(V::load(p.add(i)));
        }
        let top = V::splat(top.most());
        let mut acc = V::splat(0.0);
        for i in (0..x.len()).step_by(L) {
            let v = exp(V::load(p.add(i)).sub(top));
            v.store(p.add(i));
            acc = acc.add(v);
        }
        let r = V::splat(1.0 / acc.sum());
        for i in (0..x.len()).step_by(L) {
            V::load(p.add(i)).mul(r).store(p.add(i));
        }
    }
    x[n..].fill(0.0);
}

/// 前半と後半を組にして回す
#[inline(always)]
pub fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (a, b) = x.split_at_mut(cos.len());
    for (((a, b), &c), &s) in a.iter_mut().zip(b).zip(cos).zip(sin) {
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

/// 1つの問い合わせと、過去の全トークンのキーの内積を、√幅 で割ったもの。キーはトークン、次元の順
///
/// `out` の長さはLの倍数に切り上げておく。はみ出す分は、`keys` にある値から計算され、意味を持たない。
#[inline(always)]
pub unsafe fn scores<V: Simd>(q: &[f32], keys: &[f32], out: &mut [f32]) {
    let w = q.len();
    assert!(w.is_multiple_of(L) && out.len().is_multiple_of(L) && keys.len() >= out.len() * w);
    unsafe {
        let (q, r) = (q.as_ptr(), V::splat(1.0 / (w as f32).sqrt()));
        for at in (0..out.len()).step_by(L) {
            let mut acc = [V::splat(0.0); L];
            for (t, acc) in acc.iter_mut().enumerate() {
                let k = keys.as_ptr().add((at + t) * w);
                *acc = V::load(q).mul(V::load(k));
                for d in (L..w).step_by(L) {
                    *acc = V::load(q.add(d)).fma(V::load(k.add(d)), *acc);
                }
            }
            V::sums(acc).mul(r).store(out.as_mut_ptr().add(at));
        }
    }
}

/// 重みをつけた値の合計を求め、その最小と最大を返す。
#[inline(always)]
pub unsafe fn mix<V: Simd>(weights: &[f32], values: &[f32], out: &mut [f32]) -> [f32; 2] {
    let w = out.len();
    assert!(w.is_multiple_of(L) && values.len() >= weights.len() * w);
    unsafe {
        let mut range = Range::<V>::new();
        // 幅64のヘッドなら、足し先は4本のレジスタに収まる。
        for start in (0..w).step_by(4 * L) {
            let n = ((w - start) / L).min(4);
            let mut acc = [V::splat(0.0); 4];
            for (t, &p) in weights.iter().enumerate() {
                let (p, v) = (V::splat(p), values.as_ptr().add(t * w + start));
                for (i, acc) in acc[..n].iter_mut().enumerate() {
                    *acc = p.fma(V::load(v.add(i * L)), *acc);
                }
            }
            for (i, v) in acc[..n].iter().enumerate() {
                v.store(out.as_mut_ptr().add(start + i * L));
                range.add(*v);
            }
        }
        range.get()
    }
}

/// 1回にまとめる問い合わせの数。[`L`] と同じで、レジスタの1要素が1つの問い合わせになる
pub const GROUP: usize = L;

/// これだけの数がそろえば、1つずつより [`attend`] のほうが速い
pub const ENOUGH: usize = 3;

/// 問い合わせ `q`(最大 [`GROUP`] 個)の注意をまとめて求める。`i` 番目は、先頭の `start + i + 1` トークンだけを見る。
///
/// 要素ごとに別の問い合わせを置くので、横方向の足し算が要らない。`out(i)` は、`i` 番目の結果を書く場所
/// (幅 `w`)。結果の最小と最大で `ranges` を広げる。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attend<V: Simd>(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    w: usize,
    scores: &mut [f32],
    ranges: &mut [[f32; 2]],
    out: impl Fn(usize) -> *mut f32,
) {
    /// 続けて使うトークンの数。値と重みがL1に収まる
    const BLOCK: usize = 64;
    let rows = ranges.len();
    let len = start + rows;
    assert!(w.is_multiple_of(L) && q.len() == w * L && (1..=GROUP).contains(&rows));
    assert!(keys.len() >= len * w && values.len() >= len * w && scores.len() >= len * L);
    let scores = scores.as_mut_ptr();
    unsafe {
        let mut top = V::splat(f32::NEG_INFINITY);
        let mut t = 0;
        while t < len {
            let (k, s) = (keys.as_ptr().add(t * w), scores.add(t * L));
            t += match len - t {
                12.. if V::REGISTERS == 1 => dots::<V, 12>(q, k, w, t, start, s, &mut top),
                6.. => dots::<V, 6>(q, k, w, t, start, s, &mut top),
                4.. => dots::<V, 4>(q, k, w, t, start, s, &mut top),
                2.. => dots::<V, 2>(q, k, w, t, start, s, &mut top),
                _ => dots::<V, 1>(q, k, w, t, start, s, &mut top),
            };
        }
        let r = V::splat(1.0 / (w as f32).sqrt());
        let mut sum = V::splat(0.0);
        for t in 0..len {
            let p = exp(V::load(scores.add(t * L)).sub(top).mul(r));
            p.store(scores.add(t * L));
            sum = sum.add(p);
        }
        let r = V::splat(1.0).div(sum).array();
        for from in (0..len).step_by(BLOCK) {
            let mut row = 0;
            while row < rows {
                let step = match rows - row {
                    8.. if V::REGISTERS == 1 => 8,
                    4.. => 4,
                    2.. => 2,
                    _ => 1,
                };
                // 組の中でいちばん長い行に合わせる。ほかの行がまだ見てはいけないトークンの重みは、ほぼ0になっている。
                let end = start + row + step;
                if from < end {
                    let to = end.min(from + BLOCK);
                    let (p, v) = (scores.add(from * L + row), values.as_ptr().add(from * w));
                    let part = Part { len: to - from, first: from == 0, last: to == end, row };
                    match step {
                        8 => blend::<V, 8>(p, v, w, part, &r, ranges, &out),
                        4 => blend::<V, 4>(p, v, w, part, &r, ranges, &out),
                        2 => blend::<V, 2>(p, v, w, part, &r, ranges, &out),
                        _ => blend::<V, 1>(p, v, w, part, &r, ranges, &out),
                    }
                }
                row += step;
            }
        }
    }
}

/// `T` トークンのキーと、全部の問い合わせの内積。見てはいけないものは-∞にする。`at` は最初のトークンの番号
#[inline(always)]
unsafe fn dots<V: Simd, const T: usize>(
    q: &[f32],
    keys: *const f32,
    w: usize,
    at: usize,
    start: usize,
    out: *mut f32,
    top: &mut V,
) -> usize {
    /// `HIDE[L - n..]` の先頭のn個が-∞
    static HIDE: [f32; L * 2] = {
        let mut hide = [f32::INFINITY; L * 2];
        let mut i = 0;
        while i < L {
            hide[i] = f32::NEG_INFINITY;
            i += 1;
        }
        hide
    };
    unsafe {
        let mut acc = [V::splat(0.0); T];
        for d in 0..w {
            let q = V::load(q.as_ptr().add(d * L));
            for (t, acc) in acc.iter_mut().enumerate() {
                *acc = V::splat(*keys.add(t * w + d)).fma(q, *acc);
            }
        }
        for (t, &acc) in acc.iter().enumerate() {
            let hidden = (at + t).saturating_sub(start);
            let v = acc.min(V::load(HIDE[L - hidden..].as_ptr()));
            v.store(out.add(t * L));
            *top = top.max(v);
        }
    }
    T
}

/// [`blend`] が担当する範囲
struct Part {
    len: usize,
    first: bool,
    last: bool,
    row: usize,
}

/// `R` 行ぶんの、重みをつけた値の合計。最後のトークンまで足したら `r` を掛ける。
#[inline(always)]
unsafe fn blend<V: Simd, const R: usize>(
    p: *const f32,
    values: *const f32,
    w: usize,
    part: Part,
    r: &[f32; L],
    ranges: &mut [[f32; 2]],
    out: &impl Fn(usize) -> *mut f32,
) {
    unsafe {
        let mut range = [Range::<V>::new(); R];
        for c in (0..w).step_by(L) {
            let mut acc = [V::splat(0.0); R];
            if !part.first {
                for (i, acc) in acc.iter_mut().enumerate() {
                    *acc = V::load(out(part.row + i).add(c));
                }
            }
            for t in 0..part.len {
                let v = V::load(values.add(t * w + c));
                for (i, acc) in acc.iter_mut().enumerate() {
                    *acc = V::splat(*p.add(t * L + i)).fma(v, *acc);
                }
            }
            for (i, &acc) in acc.iter().enumerate() {
                let v = if part.last { acc.mul(V::splat(r[part.row + i])) } else { acc };
                v.store(out(part.row + i).add(c));
                range[i].add(v);
            }
        }
        if part.last {
            for (i, range) in range.iter().enumerate() {
                ranges[part.row + i] = wider(ranges[part.row + i], range.get());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Level;

    /// 作業場所にゴミがあっても、どの組み合わせでも、素直に計算した結果と合うか
    ///
    /// # Safety
    /// CPUが `V` の命令に対応していること。
    unsafe fn attends<V: Simd>(level: Level) {
        const W: usize = 32;
        let mut seed = 1u32;
        let mut random = |n: usize, size: f32| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * size
            };
            (0..n).map(|_| next()).collect()
        };
        for start in [0, 1, 5, 47, 63, 64, 130] {
            for rows in 1..=GROUP {
                let len = start + rows;
                let mut q = random(W * L, 8.0);
                // 点数の差が大きい行も混ぜる。
                q.iter_mut().step_by(L).for_each(|q| *q *= 20.0);
                let (keys, values) = (random(len * W, 8.0), random(len * W, 2.0));
                let mut scores = random(len * L, 1e9);
                let mut out = vec![f32::NAN; rows * W];
                let mut ranges = vec![[0.0; 2]; rows];
                let to = out.as_mut_ptr();
                // SAFETY: 行ごとに別の場所。命令への対応は呼び出し元が保証する。
                unsafe {
                    attend::<V>(&q, &keys, &values, start, W, &mut scores, &mut ranges, |i| to.add(i * W))
                };
                for (row, out) in out.chunks(W).enumerate() {
                    let seen = start + row + 1;
                    let score = |t: usize| -> f64 {
                        let dot = |d| f64::from(q[d * L + row]) * f64::from(keys[t * W + d]);
                        (0..W).map(dot).sum::<f64>() / (W as f64).sqrt()
                    };
                    let scores: Vec<f64> = (0..seen).map(score).collect();
                    let top = scores.iter().copied().fold(f64::MIN, f64::max);
                    let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
                    for (d, &x) in out.iter().enumerate() {
                        let mix = |t: usize| (scores[t] - top).exp() / sum * f64::from(values[t * W + d]);
                        let want: f64 = (0..seen).map(mix).sum();
                        assert!(
                            (f64::from(x) - want).abs() < 2e-5,
                            "{level:?} {start}+{rows} {row}行 {d}: {x} {want}"
                        );
                    }
                    let range = out.iter().fold([0.0f32; 2], |r, &x| [r[0].min(x), r[1].max(x)]);
                    assert_eq!(range, ranges[row]);
                }
            }
        }
    }

    #[test]
    fn gelu_is_close() {
        for n in -200_000..200_000 {
            let v = n as f32 * 1e-4;
            let x = f64::from(v);
            let want = 0.5 * x * (1.0 + (0.7978845834732056 * (x + 0.044714998453855515 * x.powi(3))).tanh());
            // SAFETY: Plainは特別な命令を使わない。
            let got = unsafe { gelu(crate::simd::Plain::splat(v)).most() };
            assert!((f64::from(got) - want).abs() < 1e-6 * want.abs().max(1.0), "{v}: {got} {want}");
        }
    }

    #[test]
    fn attention_is_right_for_every_shape() {
        for level in Level::all() {
            // SAFETY: allは、このCPUが対応しているものだけを返す。
            unsafe {
                match level {
                    #[cfg(target_arch = "x86_64")]
                    Level::Avx2 => attends::<crate::simd::Ymm>(level),
                    #[cfg(target_arch = "x86_64")]
                    Level::Vnni => attends::<crate::simd::Wide>(level),
                    #[cfg(target_arch = "aarch64")]
                    Level::Dot => attends::<crate::simd::Neon>(level),
                    _ => attends::<crate::simd::Plain>(level),
                }
            }
        }
    }
}
