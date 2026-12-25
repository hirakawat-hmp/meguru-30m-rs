//! 小数の計算。どれも決まった幅のかたまりごとに書き、呼び出し元のCPU向けの命令に自動で変換させる。
#![allow(clippy::excessive_precision)]

/// 1つのかたまりの幅。AVX-512の1レジスタ分
pub const L: usize = 16;

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_feature = "neon")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn sum(v: [f32; L]) -> f32 {
    let mut s = 0.0;
    for i in 0..L / 4 {
        s += v[i] + v[i + 4] + (v[i + 8] + v[i + 12]);
    }
    s
}

/// `x / sqrt(mean(x²) + 1e-6) * w`
#[inline(always)]
pub fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let mut acc = [0.0; L];
    for c in x.as_chunks::<L>().0 {
        for i in 0..L {
            acc[i] = fma(c[i], c[i], acc[i]);
        }
    }
    let r = 1.0 / (sum(acc) / x.len() as f32 + 1e-6).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(x).zip(w) {
        *o = x * r * w;
    }
}

/// 最小と最大。0を必ず含める(ONNXのDynamicQuantizeLinearの決まり)
#[inline(always)]
pub fn range(x: &[f32]) -> [f32; 2] {
    let (mut lo, mut hi) = ([0.0f32; L], [0.0f32; L]);
    let (chunks, rest) = x.as_chunks::<L>();
    for c in chunks {
        for i in 0..L {
            lo[i] = if c[i] < lo[i] { c[i] } else { lo[i] };
            hi[i] = if c[i] > hi[i] { c[i] } else { hi[i] };
        }
    }
    [lo.iter().chain(rest).fold(0.0, |a, &b| a.min(b)), hi.iter().chain(rest).fold(0.0, |a, &b| a.max(b))]
}

/// 量子化の幅と、0にあたる値
#[inline(always)]
pub fn scale([lo, hi]: [f32; 2]) -> (f32, i32) {
    if hi == lo {
        return (1.0, 0);
    }
    let s = (hi - lo) / 255.0;
    (s, (-lo / s).round_ties_even().clamp(0.0, 255.0) as i32)
}

#[inline(always)]
pub fn quantize(x: &[f32], (s, zero): (f32, i32), out: &mut [u8]) {
    for (o, &x) in out.iter_mut().zip(x) {
        let v = (x / s).round_ties_even() + zero as f32;
        // SAFETY: 0から255に収めたあとなので、i32の範囲に入る。
        *o = unsafe { v.clamp(0.0, 255.0).to_int_unchecked::<i32>() } as u8;
    }
}

/// GELUのtanh近似
#[inline(always)]
pub fn gelu(x: &mut [f32]) {
    for x in x {
        let v = *x;
        let t = (0.7978845834732056 * (v + 0.044714998453855515 * (v * (v * v)))).clamp(-9.0, 9.0);
        let q = t * t;
        let mut p = fma(q, -2.76076847742355e-16, 2.00018790482477e-13);
        p = fma(p, q, -8.60467152213735e-11);
        p = fma(p, q, 5.12229709037114e-08);
        p = fma(p, q, 1.48572235717979e-05);
        p = fma(p, q, 6.37261928875436e-04);
        p = fma(p, q, 4.89352455891786e-03) * t;
        let mut d = fma(q, 1.19825839466702e-06, 1.18534705686654e-04);
        d = fma(d, q, 2.26843463243900e-03);
        d = fma(d, q, 4.89352518554385e-03);
        *x = 0.5 * (v * (1.0 + p / d));
    }
}

/// 0以下の値のexp
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = if x < -87.0 { -87.0 } else { x };
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = fma(n, -0.693359375, x);
    let r = fma(n, 2.12194440e-4, r);
    let mut p = fma(r, 1.9875691500e-4, 1.3981999507e-3);
    p = fma(p, r, 8.3334519073e-3);
    p = fma(p, r, 4.1665795894e-2);
    p = fma(p, r, 1.6666665459e-1);
    p = fma(p, r, 5.0000001201e-1);
    p = fma(p, r * r, r) + 1.0;
    // SAFETY: nは-126から0の間。
    p * f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) as u32) << 23)
}

/// 先頭のn個にsoftmaxをかけ、残りを0にする。xの長さはLの倍数
#[inline(always)]
pub fn softmax(x: &mut [f32], n: usize) {
    x[n..].fill(f32::NEG_INFINITY);
    let mut top = [f32::NEG_INFINITY; L];
    for c in x.as_chunks::<L>().0 {
        for i in 0..L {
            top[i] = if c[i] > top[i] { c[i] } else { top[i] };
        }
    }
    let top = top.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut acc = [0.0; L];
    for c in x.as_chunks_mut::<L>().0 {
        for i in 0..L {
            c[i] = exp(c[i] - top);
            acc[i] += c[i];
        }
    }
    x[n..].fill(0.0);
    let r = 1.0 / sum(acc);
    for x in x {
        *x *= r;
    }
}

/// 前半と後半を組にして回す
#[inline(always)]
pub fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (a, b) = x.split_at_mut(cos.len());
    for (((a, b), &c), &s) in a.iter_mut().zip(b).zip(cos).zip(sin) {
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

/// 1つの問い合わせと、過去の全トークンのキーの内積を、√幅 で割ったもの。キーは16トークンずつ、次元、トークンの順
#[inline(always)]
pub fn scores(q: &[f32], keys: &[f32], out: &mut [f32]) {
    let r = 1.0 / (q.len() as f32).sqrt();
    let blocks = keys.chunks_exact(L * q.len());
    for (out, keys) in out.as_chunks_mut::<L>().0.iter_mut().zip(blocks) {
        let mut acc = [[0.0f32; L]; 2];
        for (q, k) in q.as_chunks::<2>().0.iter().zip(keys.as_chunks::<L>().0.as_chunks::<2>().0) {
            for half in 0..2 {
                for i in 0..L {
                    acc[half][i] = fma(q[half], k[half][i], acc[half][i]);
                }
            }
        }
        for i in 0..L {
            out[i] = (acc[0][i] + acc[1][i]) * r;
        }
    }
}

/// 重みをつけた値の合計
#[inline(always)]
pub fn mix(weights: &[f32], values: &[f32], out: &mut [f32]) {
    let w = out.len();
    if w == 64 {
        let mut acc = [0.0f32; 64];
        for (&p, v) in weights.iter().zip(values.as_chunks::<64>().0) {
            for i in 0..64 {
                acc[i] = fma(p, v[i], acc[i]);
            }
        }
        out.copy_from_slice(&acc);
        return;
    }
    out.fill(0.0);
    for (&p, v) in weights.iter().zip(values.chunks_exact(w)) {
        for (o, &v) in out.iter_mut().zip(v) {
            *o = fma(p, v, *o);
        }
    }
}
