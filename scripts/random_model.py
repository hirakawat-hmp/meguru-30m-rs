"""Meguruと同じ形で、重みが乱数のモデルをONNXで作り、ONNX Runtimeの出力を正解として保存する。

公開モデルなしで、計算の正しさを確かめるためのもの。文章は生成できない。
使い方: python scripts/random_model.py 出力先 [tiny|full]   (numpy、onnx、onnxruntime が必要)
"""
import json, os, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic

out, size = sys.argv[1], (sys.argv[2:] or ["tiny"])[0]
os.makedirs(out, exist_ok=True)
c = {"vocab": 20000, "d": 512, "heads": 8, "ffn": 2048, "recur_layers": 4, "loops": 10, "ctx": 512}
if size == "tiny":
    # 端の処理も通るように、語彙は16で割り切れない数にする
    c = {"vocab": 301, "d": 64, "heads": 4, "ffn": 112, "recur_layers": 2, "loops": 3, "ctx": 64}
V, D, H, F, R, L, C = (c[k] for k in ("vocab", "d", "heads", "ffn", "recur_layers", "loops", "ctx"))
W, S = D // H, 2 + L * R
rng = np.random.default_rng(30)
nodes, inits, seen = [], [], set()


def const(name, value):
    if name not in seen:
        seen.add(name)
        inits.append(nh.from_array(np.asarray(value), name))
    return name


def op(kind, *inputs, n=1, **attrs):
    outs = [f"t{len(nodes)}_{i}" for i in range(n)]
    nodes.append(h.make_node(kind, list(inputs), outs, **attrs))
    return outs[0] if n == 1 else outs


def weight(name, shape, scale):
    if name not in seen:
        const(name, rng.normal(0, scale, shape).astype(np.float32))
    return name


f = lambda name, v: const(name, np.float32(v))
i = lambda name, v: const(name, np.array(v, np.int64))


def norm(x, name):
    if name not in seen:
        const(name, rng.uniform(0.5, 1.5, D).astype(np.float32))
    mean = op("ReduceMean", op("Mul", x, x), i("last", [-1]), keepdims=1)
    return op("Mul", op("Mul", x, op("Reciprocal", op("Sqrt", op("Add", mean, f("eps", 1e-6))))), name)


def linear(x, name, a, b):
    return op("MatMul", x, weight(name, (a, b), 1 / np.sqrt(a)))


def rope(x):
    a, b = op("Split", x, n=2, axis=-1, num_outputs=2)
    return op("Concat", op("Sub", op("Mul", a, cos), op("Mul", b, sin)),
              op("Add", op("Mul", b, cos), op("Mul", a, sin)), axis=-1)


presents = []


def block(x, name):
    slot = len(presents)
    old_k, old_v = op("Split", op("Gather", "past", i(f"slot{slot}", slot), axis=0), n=2, axis=0, num_outputs=2)
    old_k, old_v = (op("Squeeze", o, i("first", [0])) for o in (old_k, old_v))
    y = linear(norm(x, name + ".n1.weight"), name + ".qkv.weight", D, 3 * D)
    q, k, v = (op("Transpose", op("Reshape", p, i("split", [1, -1, H, W])), perm=[0, 2, 1, 3])
               for p in op("Split", y, n=3, axis=-1, num_outputs=3))
    q, k = rope(q), rope(k)
    k, v = op("Concat", old_k, k, axis=2), op("Concat", old_v, v, axis=2)
    presents.append(op("Unsqueeze", op("Concat", k, v, axis=0), i("one_two", [0, 2])))
    score = op("Div", op("MatMul", q, op("Transpose", k, perm=[0, 1, 3, 2])), f("root", np.sqrt(W)))
    y = op("MatMul", op("Softmax", op("Add", score, mask), axis=-1), v)
    y = op("Reshape", op("Transpose", y, perm=[0, 2, 1, 3]), i("merge", [1, -1, D]))
    x = op("Add", x, linear(y, name + ".o.weight", D, D))
    u = linear(norm(x, name + ".n2.weight"), name + ".up.weight", D, F)
    cube = op("Mul", op("Mul", op("Mul", u, u), u), f("cube", 0.044715))
    g = op("Add", op("Tanh", op("Mul", op("Add", u, cube), f("s2pi", np.sqrt(2 / np.pi)))), f("one", 1))
    g = op("Mul", op("Mul", u, g), f("half", 0.5))
    return op("Add", x, linear(g, name + ".down.weight", F, D))


angle = np.outer(np.arange(C), 10000.0 ** (-np.arange(W // 2) * 2 / W))
const("cos", np.cos(angle).astype(np.float32)), const("sin", np.sin(angle).astype(np.float32))
const("mask", np.triu(np.full((C, C), -np.inf, np.float32), 1))
start = op("Gather", op("Shape", "past"), i("axis4", [4]), axis=0)
end = op("Add", start, op("Gather", op("Shape", "ids"), i("axis1", [1]), axis=0))
cos, sin = op("Slice", "cos", start, end), op("Slice", "sin", start, end)
mask = op("Slice", op("Slice", "mask", start, end, i("first", [0])), i("first", [0]), end, i("second", [1]))
x = op("Gather", weight("emb.weight", (V, D), 1.0), "ids")
x = block(x, "prelude")
for n in range(L):
    x = op("Add", x, weight(f"loop_emb.{n}", (D,), 0.1))
    for r in range(R):
        x = block(x, f"recur.{r}")
x = block(x, "coda")
x = norm(op("Gather", x, i("final", -1), axis=1), "norm.weight")
const("head", next(nh.to_array(t) for t in inits if t.name == "emb.weight").T.copy())
nodes.append(h.make_node("MatMul", [x, "head"], ["logits"]))
nodes.append(h.make_node("Concat", presents, ["present"], axis=0))
shape = lambda n: [S, 2, 1, H, n, W]
graph = h.make_graph(nodes, "meguru", [h.make_tensor_value_info("ids", T.INT64, [1, "t"]),
                                       h.make_tensor_value_info("past", T.FLOAT, shape("p"))],
                     [h.make_tensor_value_info("logits", T.FLOAT, [1, V]),
                      h.make_tensor_value_info("present", T.FLOAT, shape("n"))], inits)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
onnx.checker.check_model(model)
onnx.save(model, f"{out}/float.onnx")
quantize_dynamic(f"{out}/float.onnx", f"{out}/model.int8.onnx", weight_type=QuantType.QInt8)
os.remove(f"{out}/float.onnx")
json.dump(c, open(f"{out}/config.json", "w"))


def run(threads, level):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.graph_optimization_level = threads, level
    s = ort.InferenceSession(f"{out}/model.int8.onnx", o, providers=["CPUExecutionProvider"])
    past, got = np.empty(shape(0), np.float32), []
    for ids in calls:
        logits, past = s.run(None, {"ids": np.array([ids]), "past": past})
        got.append(logits[0])
    return np.stack(got)


# 長さ1と、4や16で割り切れない長さのプロンプトのあと、1トークンずつ
calls = [rng.integers(0, V, 13).tolist()] + [[int(t)] for t in rng.integers(0, V, 20)]
want = run(1, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
other = run(1, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
print("ONNX Runtime、最適化の有無による差(標準偏差比):", np.abs(want - other).max() / want.std(), "logits std", want.std())
json.dump({"calls": calls}, open(f"{out}/calls.json", "w"))
want.astype("<f4").tofile(f"{out}/logits.f32")
print({n: os.path.getsize(f"{out}/{n}") for n in os.listdir(out)})
