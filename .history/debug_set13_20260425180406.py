import json, os
import numpy as np

def fn(g):
    g = np.array(g)
    vals = [v for v in np.unique(g) if v != 0]
    if len(vals) < 2:
        return g

    counts = {v: np.sum(g == v) for v in vals}
    container = max(counts, key=counts.get)
    others = [v for v in vals if v != container]
    pattern_color = others[0]

    pts = np.argwhere(g == container)
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0)

    sub = g[r0:r1+1, c0:c1+1]
    pattern = (sub == pattern_color)

    rows = [i for i in range(pattern.shape[0]) if np.any(pattern[i])]
    if not rows:
        return g

    compressed = pattern[rows]

    out = np.zeros_like(g)

    for i in range(len(compressed)):
        for j in range(compressed.shape[1]):
            if compressed[i, j]:
                rr = r0 - len(compressed) + i
                cc = c0 + j
                if 0 <= rr < g.shape[0]:
                    out[rr, cc] = pattern_color

    out[g == container] = container
    return out

with open(os.path.join("Milestones", "C", "f8a8fe49.json")) as f:
    data = json.load(f)

for i, ex in enumerate(data["train"]):
    x = np.array(ex["input"])
    y = np.array(ex["output"])
    pred = fn(x)

    print("\nTRAIN", i)
    print("Exact:", np.array_equal(pred, y))
    print("Pixel match:", np.mean(pred == y))
    if not np.array_equal(pred, y):
        diff = np.argwhere(pred != y)
        print("First diffs:", diff[:30].tolist())
        print("Pred:")
        print(pred.tolist())
        print("True:")
        print(y.tolist())