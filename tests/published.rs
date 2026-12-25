//! 公開モデルで、ONNX Runtimeの出力との差が、ONNX Runtime自身の差に収まるかを確かめる。
//! 正解は `scripts/golden.py` で作った。モデルは `scripts/fetch-models.sh` で取得する。
use std::sync::Arc;

use meguru_30m_rs::{Model, Session};

/// ONNX Runtime 1.32.0が、最適化の有無だけで変わる量。誤差は `scripts/golden.py` の出力。1位が変わる割合は、
/// 数の多い `bench/noise.py` で測った1387回中67回から、293回あたりに直した
const ERROR: f32 = 0.105;
const FLIPS: usize = 14;

#[test]
#[ignore = "公開モデルが必要"]
fn stays_within_onnx_runtimes_own_noise() {
    let read = |name: &str| std::fs::read(format!("tests/golden/{name}")).unwrap();
    let model = Arc::new(Model::new(&std::fs::read("models/model.int8.onnx").unwrap()).unwrap());
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&read("cases.json")).unwrap();
    let places: Vec<Vec<usize>> = serde_json::from_slice(&read("where.json")).unwrap();
    let logits = read("logits.f32");
    let mut golden = places.iter().zip(logits.as_chunks::<256>().0);
    for threads in [1, 3] {
        let mut s = Session::new(model.clone(), threads);
        let (mut worst, mut sum, mut flips, mut steps, mut same) = (0.0f32, 0.0, 0, 0, 0);
        for case in &cases {
            let ids = |name: &str| -> Vec<u32> { serde_json::from_value(case[name].clone()).unwrap() };
            let (prompt, made) = (ids("prompt"), ids("made"));
            s.truncate(0);
            let mut clean = true;
            for n in 0..made.len() {
                let x = if n == 0 { s.feed(&prompt) } else { s.feed(&made[n - 1..n]) }.unwrap();
                let (places, want) = golden.next().unwrap();
                let want: Vec<f32> = want.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                let (mut off, mut all) = (0.0, 0.0);
                for (&p, w) in places.iter().zip(want) {
                    off += (x[p] - w).powi(2);
                    all += w * w;
                }
                let e = (off / all).sqrt();
                worst = worst.max(e);
                sum += e;
                let top = (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
                clean &= top == made[n] as usize;
                flips += usize::from(top != made[n] as usize);
                steps += 1;
            }
            same += usize::from(clean);
        }
        println!(
            "{threads}スレッド: 相対誤差 最大{worst:.2e} 平均{:.2e}、1位の違い {flips}/{steps}、文の一致 {same}/{}",
            sum / steps as f32,
            cases.len()
        );
        assert!(worst <= ERROR && flips <= FLIPS);
        golden = places.iter().zip(logits.as_chunks::<256>().0);
    }
}
