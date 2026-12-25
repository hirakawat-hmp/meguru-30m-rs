//! 速さを測り、1行のJSONで出す。`bench/ort_bench.py` と同じ入力と測り方。
//!
//! 使い方: cargo run --release --example bench -- [スレッド数] [プロンプトの長さ] [生成する数] [回数]
use std::sync::Arc;
use std::time::Instant;

use meguru_30m_rs::{Level, Model, Session};

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("数")).collect();
    let arg = |n: usize, default| args.get(n).copied().unwrap_or(default);
    let (threads, prompt, tokens, runs) = (arg(0, 1), arg(1, 32), arg(2, 64), arg(3, 7));
    let model = Arc::new(Model::new(&std::fs::read("models/model.int8.onnx").expect("models/")).unwrap());
    let level = std::env::var("LEVEL").ok().map(|name| {
        Level::all().into_iter().find(|l| format!("{l:?}").eq_ignore_ascii_case(&name)).expect("LEVEL")
    });
    let used = level.unwrap_or(Level::all()[0]);
    let mut s = Session::with_level(model, threads, used);
    let ids: Vec<u32> = (0..prompt as u32).map(|i| i * 37 % 19000 + 300).collect();
    let best = |x: &[f32]| (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32;
    let (mut prefill, mut decode) = (vec![], vec![]);
    for _ in 0..=runs {
        s.truncate(0);
        let t = Instant::now();
        let mut next = best(s.feed(&ids).unwrap());
        prefill.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        for _ in 0..tokens {
            next = best(s.feed(&[next]).unwrap());
        }
        decode.push(t.elapsed().as_secs_f64() * 1e3 / tokens as f64);
    }
    let stats = |v: &mut Vec<f64>| {
        v.remove(0);
        v.sort_by(f64::total_cmp);
        (v[0], v[v.len() / 2])
    };
    let ((a, b), (c, d)) = (stats(&mut prefill), stats(&mut decode));
    println!(
        "{{\"engine\": \"meguru-30m-rs {used:?}\", \"threads\": {threads}, \"prefill_ms\": [{a:.3}, {b:.3}], \
         \"decode_ms_per_token\": [{c:.3}, {d:.3}], \"tokens_per_s\": {:.1}, \"best_s\": {:.6}}}",
        1e3 / d,
        c / 1e3
    );
}
