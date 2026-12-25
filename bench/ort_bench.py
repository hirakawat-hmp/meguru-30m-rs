"""Time the published INT8 model on ONNX Runtime, the way chat.py runs it, and print one JSON line."""
import argparse, json, statistics, time
from pathlib import Path
import numpy as np, onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument("--models", default=str(Path(__file__).parent.parent / "models"))
p.add_argument("--threads", type=int, default=1)
p.add_argument("--prompt", type=int, default=32)
p.add_argument("--tokens", type=int, default=64)
p.add_argument("--runs", type=int, default=7)
a = p.parse_args()
o = ort.SessionOptions(); o.intra_op_num_threads = a.threads
s = ort.InferenceSession(f"{a.models}/model.int8.onnx", o, providers=["CPUExecutionProvider"])
ids = (np.arange(a.prompt, dtype=np.int64) * 37 % 19000 + 300)[None]
prefill, decode = [], []
for _ in range(a.runs + 1):
    t = time.perf_counter()
    x, c = s.run(["logits", "present"], {"ids": ids, "past": np.empty((42, 2, 1, 8, 0, 64), np.float32)})
    prefill.append(time.perf_counter() - t)
    t = time.perf_counter()
    for _ in range(a.tokens):
        x, c = s.run(["logits", "present"], {"ids": np.array([[int(x[0].argmax())]]), "past": c})
    decode.append((time.perf_counter() - t) / a.tokens)
ms = lambda v, f: round(f(v[1:]) * 1000, 3)
print(json.dumps({"engine": f"onnxruntime {ort.__version__}", "threads": a.threads,
    "prefill_ms": [ms(prefill, min), ms(prefill, statistics.median)],
    "decode_ms_per_token": [ms(decode, min), ms(decode, statistics.median)],
    "tokens_per_s": round(1 / statistics.median(decode[1:]), 1)}))
