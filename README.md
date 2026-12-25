<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/header-dark.svg">
    <img alt="meguru-30m-rs: 日本語会話モデル Meguru-30M の高速な推論エンジン。Rust製で、公開された重みのまま、GPUなしで動く" src=".github/images/header-light.svg" width="100%">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/hirakawat-hmp/meguru-30m-rs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/hirakawat-hmp/meguru-30m-rs/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Rust 1.100" src="https://img.shields.io/badge/rust-1.100-b7410e?logo=rust">
  <img alt="Linux, macOS, Windows" src="https://img.shields.io/badge/os-Linux%20%7C%20macOS%20%7C%20Windows-555">
</p>

*A fast CPU inference engine in Rust for the Japanese chat model [Meguru-30M](https://huggingface.co/alfredplpl/Meguru-30M-onnx). It runs the published INT8 weights as they are. Unofficial.*

日本語で短い会話をするモデル [Meguru-30M](https://huggingface.co/alfredplpl/Meguru-30M-onnx) の、CPU向けの推論エンジンです。公開されているONNXファイルの重みを、再学習も再量子化もせずにそのまま読み、計算方法の改良だけで高速化しました。GPUもサーバーも不要で、入力した文章を外部に送信しません。

## 速度

同じモデルを、同じCPUの1スレッドで動かして、[ONNX Runtime](https://onnxruntime.ai/) 1.32.0と比べました。値は1トークンを生成する時間です。

| CPU | ONNX Runtime | meguru-30m-rs | |
|---|---:|---:|---:|
| Intel Xeon 2.10GHz(クラウド) | 21.3 ms | **7.5 ms** | 2.8倍速 |
| Apple M1(GitHub Actionsの仮想マシン) | 14.1 ms | **5.0 ms** | 2.8倍速 |
| Arm Neoverse(GitHub Actions) | 12.3 ms | **4.1 ms** | 3.0倍速 |

長い文を入れたときに、最初の1文字が出るまでの時間は、CPUによって、ONNX Runtimeとほぼ同じか、2倍あまりの速さです。スレッドを増やしたときの速さや、測定の方法は [計測と検証](docs/benchmark.md) に載せています。

## 使い方

ビルドにはRust([rustup](https://rustup.rs/))が必要です。

```sh
git clone https://github.com/hirakawat-hmp/meguru-30m-rs && cd meguru-30m-rs
scripts/fetch-models.sh     # 公開モデルを models/ に取得(約43 MB)
cargo run --release
```

```
ユーザー: おはようございます！
アシスタント: おはようございます！
ユーザー: 今日は晴れていますか？
アシスタント: 今日は晴れてますね！
ユーザー: カリカリのベーコンは好きですか？
アシスタント: 大好きです！
```

1行ずつ入力して会話できます。`cargo run --release -- "おはようございます！"` のように、話しかける文を引数で渡すこともできます。会話の書式と既定値は、公開元の `chat.py` と同じです。スレッドの数などのオプションは `--help` で確認できます。

### Rust

crates.ioには公開していないので、GitHubのリポジトリを指定します。

```toml
[dependencies]
meguru-30m-rs = { git = "https://github.com/hirakawat-hmp/meguru-30m-rs" }
```

```rust
use meguru_30m_rs::{Chat, Options};

let mut chat = Chat::from_folder("models".as_ref(), 4, 1)?; // スレッドの数、乱数の種
let answer = chat.reply("おはようございます！", &Options::default(), |text| print!("{text}"))?;
```

トークンを直接渡してlogitsを受け取るには `Session` を使います。

## しくみ

Meguru-30Mは、同じ4層を10回繰り返して使うモデルです。1トークンを作るたびに同じ重みを10回読むので、計算そのものより、重みをメモリから読む時間が効きます。

高速化のために、主に次のことをしています。

- 重みを計算する順に並べ直し、1回の生成で先頭から順に読む
- x86-64のAMX、AVX-512 VNNI、AVX-VNNI、AVX2と、Armのi8mm、dotprodを、CPUに合わせて使い分ける
- プロンプトは、同じ重みに複数のトークンを続けて掛け、その間に次の重みを読み込む
- attentionを、最大16トークンまとめて計算する
- 全スレッドが1トークンを通して一緒に走り、受け渡しを1層に5回だけにする

このうち小数の計算とAVX2の行列積は、[Blood](https://github.com/anomalyco/blood) という言語でも試作し、速さを比べながら詰めました。Bloodは試作だけに使い、このリポジトリのコードはすべてRustです。

## 正確さ

重みは公開版と同じですが、計算の順番が違うので、出力はONNX Runtimeとごくわずかに違います。その違いは、ONNX Runtime自身の設定(グラフの最適化の有無)を変えたときと同じ大きさです。

1,387トークンの日本語で、ONNX Runtimeの既定の設定と比べました。

| | 最も確からしいトークンが変わる数 | 次のトークンの負の対数尤度 |
|---|---:|---:|
| ONNX Runtime(既定) | – | 6.0860 |
| ONNX Runtime(最適化なし) | 67 | 6.0880 |
| **meguru-30m-rs** | 66 | 6.0862 |

## 開発

```sh
cargo test                                  # モデルを使わないテスト
cargo test --release -- --include-ignored   # 公開モデルを使うテストも含める
```

変更のたびに、Linux(x86-64、arm64)、macOS(Apple Silicon)、Windowsですべてのテストを実行しています。書き直すときに守る条件は [CONTRACT.md](CONTRACT.md)、測定の方法と結果は [計測と検証](docs/benchmark.md) にまとめています。

## ライセンス

コードはApache-2.0です([LICENSE](LICENSE)、[NOTICE](NOTICE))。モデルはこのリポジトリに含まれていないので、公開元から取得します。Meguru-30MはMITライセンスです。個人による非公式の実装で、モデルの作者とは関係ありません。
