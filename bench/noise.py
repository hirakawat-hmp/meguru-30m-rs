"""日本語の文章で、このエンジンとONNX Runtimeの差を、ONNX Runtime自身の設定による差と比べる。

使い方: python bench/noise.py 文章.txt...   (先に cargo build --release --examples)
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent.parent
LEVELS = {"all": 99, "extended": 2, "basic": 1, "disable": 0}


def score(job):
    name, seqs = job
    if name == "rust":
        text = "\n".join(map(json.dumps, seqs))
        raw = subprocess.run([root / "target/release/examples/score"], input=text.encode(), stdout=subprocess.PIPE, check=True, cwd=root)
        return np.frombuffer(raw.stdout, "<f4").reshape(-1, 20000)
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.graph_optimization_level = 1, ort.GraphOptimizationLevel(LEVELS[name])
    s = ort.InferenceSession(str(root / "models/model.int8.onnx"), o, providers=["CPUExecutionProvider"])
    rows = []
    for ids in seqs:
        past = np.empty((42, 2, 1, 8, 0, 64), np.float32)
        for step in [ids[:8]] + [[t] for t in ids[8:]]:
            x, past = s.run(["logits", "present"], {"ids": np.array([step]), "past": past})
            rows.append(x[0])
    return np.stack(rows)


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(root / "models/tokenizer.json"))
    ids = tok.encode("\n".join(Path(p).read_text() for p in sys.argv[1:])).ids[:1600]
    seqs = [ids[i:i + 81] for i in range(0, len(ids) - 80, 80)]
    target = np.concatenate([s[8:] for s in seqs])
    feed = [s[:-1] for s in seqs]
    names = ["all", "extended", "basic", "disable", "rust"]
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(names, pool.map(score, [(n, feed) for n in names])))
    base = got["all"].astype(np.float64)
    for n in names:
        x = got[n].astype(np.float64)
        e = np.linalg.norm(x - base, axis=1) / np.linalg.norm(base, axis=1)
        m = x.max(1, keepdims=True)
        nll = (m[:, 0] + np.log(np.exp(x - m).sum(1)) - x[np.arange(len(x)), target])
        print(f"{n:9} 相対誤差 平均{e.mean():.2e} 最大{e.max():.2e}  1位の違い {int((x.argmax(1) != base.argmax(1)).sum())}/{len(x)}  次のトークンの負の対数尤度 {nll.mean():.4f}")
