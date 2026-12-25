//! 公開元の `chat.py` と同じ書式と既定値の会話。
use std::path::Path;
use std::sync::Arc;

use crate::tokenizer::Tokenizer;
use crate::{Error, Model, Result, Session};

/// 返答を考えるときに見る、これまでのやりとりの数
const MEMORY: usize = 2;

#[derive(Clone, Debug)]
pub struct Options {
    /// 0なら、いつも最も確からしいトークンを選ぶ
    pub temperature: f32,
    pub top_k: usize,
    pub max_new_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { temperature: 0.7, top_k: 40, max_new_tokens: 64 }
    }
}

pub struct Chat {
    session: Session,
    tokenizer: Tokenizer,
    eos: u32,
    /// `session` が覚えているトークン
    fed: Vec<u32>,
    history: Vec<(String, String)>,
    random: u64,
}

fn prompt(history: &[(String, String)], message: &str) -> String {
    let past: String =
        history.iter().map(|(user, answer)| format!("ユーザー: {user}\nアシスタント: {answer}\n")).collect();
    format!("{past}ユーザー: {message}\nアシスタント: ")
}

impl Chat {
    /// `folder` にある `model.int8.onnx` と `tokenizer.json` を読む。`seed` が同じなら、同じ会話を再現できる。
    pub fn from_folder(folder: &Path, threads: usize, seed: u64) -> Result<Chat> {
        let read = |name| {
            let path = folder.join(name);
            std::fs::read(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))
        };
        let tokenizer = Tokenizer::new(&read("tokenizer.json")?)?;
        let model = Arc::new(Model::new(&read("model.int8.onnx")?)?);
        Chat::new(Session::new(model, threads), tokenizer, seed)
    }

    pub fn new(mut session: Session, tokenizer: Tokenizer, seed: u64) -> Result<Chat> {
        session.truncate(0);
        let eos = tokenizer.id("<eos>").ok_or_else(|| Error::new("<eos> がありません"))?;
        Ok(Chat { session, tokenizer, eos, fed: vec![], history: vec![], random: seed })
    }

    /// これまでのやりとりを忘れる。
    pub fn forget(&mut self) {
        self.history.clear();
    }

    /// 返答を作る。できた部分から順に `print` に渡し、最後に全体を返す。
    pub fn reply(&mut self, message: &str, options: &Options, mut print: impl FnMut(&str)) -> Result<String> {
        let context = self.session.model().context;
        if options.max_new_tokens == 0
            || options.top_k == 0
            || !(0.0..f32::INFINITY).contains(&options.temperature)
        {
            return Err(Error::new("max_new_tokens と top_k は1以上、temperature は0以上にしてください"));
        }
        let mut recent = &self.history[self.history.len().saturating_sub(MEMORY)..];
        let mut ids = self.tokenizer.encode(&prompt(recent, message));
        while !recent.is_empty() && ids.len() + options.max_new_tokens > context {
            recent = &recent[1..];
            ids = self.tokenizer.encode(&prompt(recent, message));
        }
        if ids.len() >= context {
            return Err(Error::new("メッセージが長すぎます。短くしてください"));
        }

        // 前の会話と同じ書き出しは、計算し直さない。
        let same = self.fed.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        self.fed.truncate(same);
        self.session.truncate(same);
        let mut step = ids[same..].to_vec();
        let (mut answer, mut shown) = (vec![], 0);
        for _ in 0..options.max_new_tokens.min(context - ids.len()) {
            let logits = self.session.feed(&step)?;
            let token = pick(logits, options, &mut self.random);
            self.fed.append(&mut step);
            if token == self.eos {
                break;
            }
            answer.extend_from_slice(self.tokenizer.bytes(token));
            step.push(token);
            shown = show(&answer, shown, &mut print);
        }
        // 文字の途中で終わったか、文字にならないバイトがあれば、残りを置き換え文字にして渡す。
        let rest = String::from_utf8_lossy(&answer[shown..]);
        let rest = if shown == 0 { rest.trim() } else { rest.trim_end() };
        if !rest.is_empty() {
            print(rest);
        }
        let answer = String::from_utf8_lossy(&answer).trim().to_owned();
        self.history.push((message.to_owned(), answer.clone()));
        Ok(answer)
    }
}

/// 文字としてそろった部分のうち、まだ渡していないものを渡す。前後の空白は、返答に含めないので渡さない。
fn show(answer: &[u8], shown: usize, print: &mut impl FnMut(&str)) -> usize {
    let ready = match std::str::from_utf8(&answer[shown..]) {
        Ok(text) => text,
        Err(e) => std::str::from_utf8(&answer[shown..shown + e.valid_up_to()]).unwrap(),
    };
    let start = if answer[..shown].is_empty() { ready.len() - ready.trim_start().len() } else { 0 };
    let ready = ready.trim_end();
    if ready.len() <= start {
        return shown;
    }
    print(&ready[start..]);
    shown + ready.len()
}

fn pick(logits: &[f32], options: &Options, random: &mut u64) -> u32 {
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let higher = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    let k = if options.temperature == 0.0 { 1 } else { options.top_k.min(order.len()) };
    order.select_nth_unstable_by(k - 1, higher);
    order.truncate(k);
    if k == 1 {
        return order[0];
    }
    order.sort_unstable_by(higher);
    let top = logits[order[0] as usize];
    let weight = |id: &u32| (f64::from(logits[*id as usize] - top) / f64::from(options.temperature)).exp();
    let mut left = next(random) * order.iter().map(weight).sum::<f64>();
    let chosen = order.iter().find(|id| {
        left -= weight(id);
        left < 0.0
    });
    *chosen.unwrap_or(&order[0])
}

/// 0以上1未満の乱数(SplitMix64)
fn next(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_only_whole_characters_and_no_outer_spaces() {
        let text = " こん にちは🥓 \n";
        let mut answer = vec![];
        let (mut shown, mut printed) = (0, String::new());
        for &b in text.as_bytes() {
            answer.push(b);
            shown = show(&answer, shown, &mut |s| printed += s);
        }
        assert_eq!(printed, text.trim());
    }

    #[test]
    fn picks_in_proportion() {
        let logits = [0.0, 2.0f32.ln(), -9.0, 0.0];
        let options = Options { temperature: 1.0, top_k: 3, ..Options::default() };
        let mut random = 1;
        let mut count = [0; 4];
        for _ in 0..40_000 {
            count[pick(&logits, &options, &mut random) as usize] += 1;
        }
        assert_eq!(count[2], 0);
        assert!((count[1] as f64 / 40_000.0 - 0.5).abs() < 0.02, "{count:?}");
        assert_eq!(pick(&logits, &Options { temperature: 0.0, ..options }, &mut random), 1);
    }
}
