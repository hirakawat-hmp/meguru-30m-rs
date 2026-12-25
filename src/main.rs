use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use meguru_30m_rs::{Chat, Options};

const HELP: &str = "日本語の会話モデル Meguru-30M と話す

使い方: meguru-30m-rs [オプション] [メッセージ...]

メッセージを並べると、順に話しかけて返答を表示します。省略すると、1行ずつ入力して会話できます。

  -m, --models <フォルダ>     model.int8.onnx と tokenizer.json の場所(既定: models)
  -t, --threads <数>          スレッドの数(既定: CPUの数。最大4)
      --temperature <数>      大きいほど返答が多様になる。0なら毎回同じ(既定: 0.7)
      --top-k <数>            候補にするトークンの数(既定: 40)
      --max-new-tokens <数>   返答の最大の長さ(既定: 64)
      --seed <数>             乱数の種。同じ値なら同じ返答になる
  -v, --verbose               かかった時間を表示する
  -h, --help                  この説明を表示する";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut models = PathBuf::from("models");
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let mut seed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let (mut options, mut messages, mut verbose) = (Options::default(), vec![], false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} の値がありません"));
        let wrong = |e: &dyn std::fmt::Display| format!("{arg}: {e}");
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-v" | "--verbose" => verbose = true,
            "-m" | "--models" => models = value()?.into(),
            "-t" | "--threads" => threads = value()?.parse().map_err(|e| wrong(&e))?,
            "--temperature" => options.temperature = value()?.parse().map_err(|e| wrong(&e))?,
            "--top-k" => options.top_k = value()?.parse().map_err(|e| wrong(&e))?,
            "--max-new-tokens" => options.max_new_tokens = value()?.parse().map_err(|e| wrong(&e))?,
            "--seed" => seed = value()?.parse().map_err(|e| wrong(&e))?,
            "--" => messages.extend(args.by_ref()),
            _ if arg.starts_with('-') => return Err(format!("{arg} というオプションはありません").into()),
            _ => messages.push(arg),
        }
    }

    let clock = Instant::now();
    let mut chat = Chat::from_folder(&models, threads, seed)?;
    if verbose {
        eprintln!("読み込み {:.0} ms", clock.elapsed().as_secs_f64() * 1e3);
    }
    let mut talk = |message: &str| -> Result<()> {
        let clock = Instant::now();
        let mut first = None;
        print!("アシスタント: ");
        std::io::stdout().flush()?;
        let answer = chat.reply(message, &options, |text| {
            first.get_or_insert_with(|| clock.elapsed());
            print!("{text}");
            let _ = std::io::stdout().flush();
        });
        println!();
        answer?;
        if verbose {
            let ms = |t: std::time::Duration| t.as_secs_f64() * 1e3;
            eprintln!(
                "最初の文字まで {:.1} ms、全体 {:.1} ms",
                ms(first.unwrap_or_default()),
                ms(clock.elapsed())
            );
        }
        Ok(())
    };
    for message in &messages {
        println!("ユーザー: {message}");
        talk(message)?;
    }
    if messages.is_empty() {
        let asks = std::io::stdin().is_terminal();
        let ask = || {
            if asks {
                print!("ユーザー: ");
            }
            std::io::stdout().flush()
        };
        ask()?;
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            if !line.trim().is_empty()
                && let Err(e) = talk(line.trim())
            {
                eprintln!("{e}");
            }
            ask()?;
        }
    }
    Ok(())
}
