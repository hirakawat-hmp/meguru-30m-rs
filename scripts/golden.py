"""公開モデルをONNX Runtimeで動かし、照合用の正解を tests/golden/ に保存する。

使い方: python scripts/golden.py   (numpy、onnxruntime==1.32.0、tokenizers<1 が必要。先に scripts/fetch-models.sh)
cases.json: プロンプトと、温度0で生成したトークン(<eos> か64個まで)
logits.f32: 各回のlogitsのうち、上位8個と等間隔の56個。番号は where.json
"""
import json
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent.parent
out = root / "tests/golden"
out.mkdir(parents=True, exist_ok=True)
tok = Tokenizer.from_file(str(root / "models/tokenizer.json"))
EVEN = np.arange(56) * 357 + 11

single = ["おはようございます！", "今日は晴れていますか？", "趣味は何ですか？", "最近見た映画を教えてください。", "カリカリのベーコンは好きですか？",
          "明日は仕事が休みなので、どこかに出かけようと思っています。", "こんにちは", "犬と猫、どちらが好きですか？", "旅行に行くならどこがいいですか？",
          "疲れました…", "Rustって知ってる？", "What is your name?", "1+1は？", "好きな食べ物は何ですか？理由も教えてください。", "🥓", "あ",
          "週末に友達とキャンプに行って、カレーを作って食べました。とても楽しかったです。あなたは最近、何か楽しいことがありましたか？"]
chats = [["はじめまして。", "はじめまして！よろしくお願いします。", "お仕事は何をされていますか？"],
         ["おはようございます！", "おはようございます！", "今日は晴れていますか？"],
         ["音楽は聴きますか？", "はい、よく聴きます。", "どんなジャンルですか？", "ロックが好きです。", "おすすめの曲を教えてください。"]]


def text(turns):
    who = ("ユーザー: ", "アシスタント: ")
    return "\n".join([who[i % 2] + t for i, t in enumerate(turns)] + [who[1]])


prompts = [tok.encode(text(t)).ids for t in [[s] for s in single] + chats]
long = tok.encode(text(["昨日は朝から雨が降っていたので、家で本を読んで過ごしました。" * 40])).ids
prompts += [[1], long[:200], long[-440:]]


def session(level):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.graph_optimization_level = 1, level
    return ort.InferenceSession(str(root / "models/model.int8.onnx"), o, providers=["CPUExecutionProvider"])


def run(s, ids, forced=None):
    """温度0で生成する。forcedがあれば、その続きを入れてlogitsだけを得る。"""
    past, step, made, logits = np.empty((42, 2, 1, 8, 0, 64), np.float32), ids, [], []
    for n in range(64 if forced is None else max(len(forced), 1)):
        x, past = s.run(["logits", "present"], {"ids": np.array([step]), "past": past})
        logits.append(x[0])
        t = int(x[0].argmax()) if forced is None else (forced + [0])[n]
        made.append(t)
        if t == 1:
            break
        step = [t]
    return made, np.stack(logits)


if __name__ == "__main__":
    a, b = session(ort.GraphOptimizationLevel.ORT_ENABLE_ALL), session(ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    cases, where, values, worst, flips, total = [], [], [], 0, 0, 0
    for ids in prompts:
        made, x = run(a, ids)
        _, y = run(b, ids, made)
        worst = max(worst, (np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)).max())
        flips += int((x.argmax(1) != y.argmax(1)).sum())
        total += len(made)
        top2 = np.sort(x, 1)[:, -2:]
        cases.append({"prompt": ids, "made": made})
        print(len(ids), len(made), "最小の1位と2位の差", round(float((top2[:, 1] - top2[:, 0]).min()), 4), tok.decode(made)[:50])
        for row in x:
            w = np.concatenate([np.argsort(-row, kind="stable")[:8], EVEN])
            where.append(w.tolist())
            values.append(row[w])
    print(f"ONNX Runtime自身の最適化の有無による差: 相対誤差の最大 {worst:.2e}、1位が変わった回 {flips}/{total}")
    json.dump(cases, open(out / "cases.json", "w"))
    json.dump(where, open(out / "where.json", "w"))
    np.stack(values).astype("<f4").tofile(out / "logits.f32")
