//! `tokenizer.json` のうち、このモデルが使う形(GPT-2と同じバイト単位のBPE)だけを読む。
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use regex::Regex;
use serde_json::Value;

use crate::{Error, Result};

pub struct Tokenizer {
    split: Regex,
    /// 特別なトークン。文章の中にあれば、そのまま1つのトークンになる
    special: Vec<(String, u32)>,
    /// 隣りあう2つのトークンの、つなげる順番と、つなげたトークン
    merges: HashMap<(u32, u32), (u32, u32)>,
    bytes: [u32; 256],
    tokens: Vec<Vec<u8>>,
}

/// GPT-2がバイトを表すのに使う文字。印字できないバイトは256番以降の文字に置き換える。
fn letters() -> [char; 256] {
    let mut next = 256;
    std::array::from_fn(|b| match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b as u8),
        _ => {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    })
}

impl Tokenizer {
    pub fn new(file: &[u8]) -> Result<Tokenizer> {
        let bad = |what: &str| Error::new(format!("tokenizer.json の {what} が想定と違います"));
        let json: Value =
            serde_json::from_slice(file).map_err(|e| Error::new(format!("tokenizer.json: {e}")))?;
        let (model, before) = (&json["model"], &json["pre_tokenizer"]);
        if model["type"] != "BPE" || !json["normalizer"].is_null() || model["ignore_merges"] == true {
            return Err(bad("model"));
        }
        if before["type"] != "ByteLevel" || before["add_prefix_space"] == true || before["use_regex"] == false
        {
            return Err(bad("pre_tokenizer"));
        }
        let vocab: HashMap<&str, u32> = (model["vocab"].as_object().ok_or_else(|| bad("vocab"))?.iter())
            .map(|(k, v)| Some((k.as_str(), u32::try_from(v.as_u64()?).ok()?)))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("vocab"))?;
        let special: Vec<(String, u32)> = (json["added_tokens"].as_array().into_iter().flatten())
            .filter_map(|t| Some((t["content"].as_str()?.to_owned(), u32::try_from(t["id"].as_u64()?).ok()?)))
            .collect();

        let letters = letters();
        let mut bytes = [0; 256];
        for (id, letter) in bytes.iter_mut().zip(letters) {
            *id = *vocab.get(letter.to_string().as_str()).ok_or_else(|| bad("vocab"))?;
        }
        let byte: HashMap<char, u8> = (0..=255).map(|b| (letters[b as usize], b)).collect();
        let mut tokens = vec![vec![]; vocab.len()];
        for (token, &id) in &vocab {
            if !special.iter().any(|s| s.1 == id) {
                *tokens.get_mut(id as usize).ok_or_else(|| bad("vocab"))? = token
                    .chars()
                    .map(|c| byte.get(&c).copied())
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad("vocab"))?;
            }
        }
        let mut merges = HashMap::new();
        for (rank, pair) in model["merges"].as_array().ok_or_else(|| bad("merges"))?.iter().enumerate() {
            let (a, b) = (pair[0].as_str().unwrap_or(""), pair[1].as_str().unwrap_or(""));
            let id = |s: &str| vocab.get(s).copied().ok_or_else(|| bad("merges"));
            merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        let split = Regex::new(r"'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+").unwrap();
        Ok(Tokenizer { split, special, merges, bytes, tokens })
    }

    pub fn id(&self, special: &str) -> Option<u32> {
        self.special.iter().find(|s| s.0 == special).map(|s| s.1)
    }

    pub fn encode(&self, mut text: &str) -> Vec<u32> {
        let mut ids = vec![];
        loop {
            let found = self.special.iter().filter_map(|s| Some((text.find(&s.0)?, s))).min_by_key(|f| f.0);
            self.plain(&text[..found.map_or(text.len(), |f| f.0)], &mut ids);
            let Some((at, (word, id))) = found else { return ids };
            ids.push(*id);
            text = &text[at + word.len()..];
        }
    }

    fn plain(&self, text: &str, ids: &mut Vec<u32>) {
        let mut at = 0;
        while let Some(found) = self.split.find_at(text, at) {
            let mut word = found.as_str();
            // 元の正規表現の `\s+(?!\S)`。空白のあとに文字が続くなら、最後の空白は次に回す。
            if word.trim_start().is_empty() && found.end() < text.len() {
                let last = word.char_indices().next_back().map_or(0, |c| c.0);
                word = if last > 0 { &word[..last] } else { word };
            }
            self.word(word.as_bytes(), ids);
            at = found.start() + word.len();
        }
    }

    /// 順番の早い組から、左から順につなげる。
    fn word(&self, word: &[u8], ids: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let mut token: Vec<u32> = word.iter().map(|&b| self.bytes[b as usize]).collect();
        let n = token.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut back: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut queue = BinaryHeap::new();
        let look = |queue: &mut BinaryHeap<_>, token: &[u32], a: usize, b: usize| {
            if a < n
                && b < n
                && let Some(&(rank, _)) = self.merges.get(&(token[a], token[b]))
            {
                queue.push(Reverse((rank, a, token[a], token[b])));
            }
        };
        for i in 1..n {
            look(&mut queue, &token, i - 1, i);
        }
        while let Some(Reverse((_, a, left, right))) = queue.pop() {
            let b = next[a];
            if token[a] != left || b >= n || token[b] != right {
                continue;
            }
            token[a] = self.merges[&(left, right)].1;
            token[b] = GONE;
            next[a] = next[b];
            if next[a] < n {
                back[next[a]] = a;
            }
            look(&mut queue, &token, back[a], a);
            look(&mut queue, &token, a, next[a]);
        }
        ids.extend(token.into_iter().filter(|&t| t != GONE));
    }

    /// トークンが表すバイト。文字の途中で切れることがある。特別なトークンは空になる
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map_or(&[], |t| t)
    }
}
