//! トークン列(1行に1つのJSON配列)を読み、各位置のlogitsを、f32のリトルエンディアンで標準出力に書く。
//! 最初の8トークンはまとめて、残りは1つずつ渡す。`bench/noise.py` から使う。
use std::io::{BufRead, Write};
use std::sync::Arc;

use meguru_30m_rs::{Model, Session};

fn main() {
    let model = Arc::new(Model::new(&std::fs::read("models/model.int8.onnx").expect("models/")).unwrap());
    let mut s = Session::new(model, 1);
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let ids: Vec<u32> = serde_json::from_str(&line.unwrap()).unwrap();
        s.truncate(0);
        for step in std::iter::once(&ids[..8]).chain(ids[8..].chunks(1)) {
            for v in s.feed(step).unwrap() {
                out.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }
}
