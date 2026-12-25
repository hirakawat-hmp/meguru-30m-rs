//! 乱数の重みの小さなモデルで、ONNX Runtimeの出力と一致するかを確かめる。公開モデルはいらない。
use std::sync::Arc;

use meguru_30m_rs::{Level, Model, Session};

fn floats(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    let top = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0.0f32, |m, (a, b)| m.max((a - b).abs())) / top
}

#[test]
fn matches_onnx_runtime() {
    let model = Arc::new(Model::new(&std::fs::read("tests/fixtures/model.int8.onnx").unwrap()).unwrap());
    let want = floats("tests/fixtures/logits.f32");
    let calls: serde_json::Value =
        serde_json::from_slice(&std::fs::read("tests/fixtures/calls.json").unwrap()).unwrap();
    let calls: Vec<Vec<u32>> = serde_json::from_value(calls["calls"].clone()).unwrap();
    for level in Level::all() {
        let mut s = Session::with_level(model.clone(), 1, level);
        for (n, (ids, want)) in calls.iter().zip(want.chunks_exact(model.vocab)).enumerate() {
            let e = worst(s.feed(ids).unwrap(), want);
            assert!(e < 1e-5, "{level:?} {n}回目: {e}");
        }
        // まとめて渡すと足す順番が変わるが、違いは丸め誤差に収まる。
        let ids: Vec<u32> = calls[1..].iter().flatten().copied().collect();
        let mut one = vec![];
        s.truncate(13);
        for &id in &ids {
            one.push(s.feed(&[id]).unwrap().to_vec());
        }
        s.truncate(13);
        let each: Vec<_> = s.feed_each(&ids).unwrap().map(<[f32]>::to_vec).collect();
        for (n, (one, each)) in one.iter().zip(&each).enumerate() {
            let e = worst(each, one);
            assert!(e < 1e-5, "{level:?} {n}番目: {e}");
        }
        // スレッドの数を変えても、まったく同じになる。
        for threads in [2, 3, 8] {
            let mut s = Session::with_level(model.clone(), threads, level);
            s.feed(&calls[0]).unwrap();
            let other: Vec<_> = s.feed_each(&ids).unwrap().map(<[f32]>::to_vec).collect();
            assert!(each == other, "{level:?} {threads}スレッド");
        }
    }
}

#[test]
fn bad_input_is_an_error() {
    let model = Arc::new(Model::new(&std::fs::read("tests/fixtures/model.int8.onnx").unwrap()).unwrap());
    let mut s = Session::new(model.clone(), 1);
    assert!(s.feed(&[]).is_err());
    assert!(s.feed(&[model.vocab as u32]).is_err());
    assert!(s.feed(&vec![0; model.context + 1]).is_err());
    assert!(s.feed(&vec![0; model.context]).is_ok());
    assert!(s.feed(&[0]).is_err());
}
