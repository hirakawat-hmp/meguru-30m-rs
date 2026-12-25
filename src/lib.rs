//! 日本語の会話モデル [Meguru-30M](https://huggingface.co/alfredplpl/Meguru-30M-onnx) の、CPU向けの推論エンジン。
pub mod chat;
pub mod engine;
mod kernel;
mod math;
mod memory;
pub mod model;
pub mod onnx;
mod pool;
mod simd;
pub mod tokenizer;

pub use chat::{Chat, Options};
pub use engine::{Level, Session};
pub use model::Model;
pub use tokenizer::Tokenizer;

#[derive(Debug)]
pub struct Error(String);

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Error(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
