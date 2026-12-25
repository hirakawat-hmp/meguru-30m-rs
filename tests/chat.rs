//! トークン化を公開元の部品と照合し、会話が最初から計算し直したときと同じかを確かめる。
use std::path::Path;

use meguru_30m_rs::{Chat, Options, Tokenizer};

#[test]
#[ignore = "公開モデルが必要"]
fn splits_text_like_the_original() {
    let tokenizer = Tokenizer::new(&std::fs::read("models/tokenizer.json").unwrap()).unwrap();
    let cases: Vec<(String, Vec<u32>)> =
        serde_json::from_slice(&std::fs::read("tests/golden/tokens.json").unwrap()).unwrap();
    for (text, want) in cases {
        assert_eq!(tokenizer.encode(&text), want, "{text:?}");
    }
}

#[test]
#[ignore = "公開モデルが必要"]
fn keeps_a_conversation() {
    let mut chat = Chat::from_folder(Path::new("models"), 2, 1).unwrap();
    let options = Options { temperature: 0.0, ..Options::default() };
    for message in ["おはようございます！", "今日は晴れていますか？", "趣味は何ですか？", "またね。"]
    {
        let mut printed = String::new();
        let answer = chat.reply(message, &options, |text| printed += text).unwrap();
        assert!(!answer.is_empty());
        assert_eq!(printed, answer);
    }
    assert!(chat.reply(&"長い文章です。".repeat(400), &options, |_| ()).is_err());
    let long = "昨日は朝から雨が降っていました。".repeat(20);
    assert!(chat.reply(&long, &options, |_| ()).is_ok(), "古いやりとりを外して入れる");
    chat.forget();
    let again = chat.reply("おはようございます！", &options, |_| ()).unwrap();
    let first =
        Chat::from_folder(Path::new("models"), 2, 1).unwrap().reply("おはようございます！", &options, |_| ());
    assert_eq!(again, first.unwrap());
}
