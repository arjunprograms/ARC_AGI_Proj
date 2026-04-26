import json, os
import numpy as np

def fn(g):
    divider_cols = []
    for c in range(g.shape[1]):
        vals = set(int(v) for v in g[:, c])
        if len(vals) == 1 and list(vals)[0] != 0:
            divider_cols.append(c)

    print("divider_cols:", divider_cols)

    if len(divider_cols) != 2:
        return g.copy()

    c1, c2 = divider_cols
    a = g[:, :c1]
    b = g[:, c1+1:c2]
    c = g[:, c2+1:]

    print("shapes:", a.shape, b.shape, c.shape)

    out = a.copy()

    mask_b = (out == 0) & (b != 0)
    out[mask_b] = b[mask_b]

    mask_c = (out == 0) & (c != 0)
    out[mask_c] = c[mask_c]

    return out

with open(os.path.join("Milestones", "C", "cf98881b.json")) as f:
    data = json.load(f)

for i, ex in enumerate(data["train"]):
    x = np.array(ex["input"])
    y = np.array(ex["output"])
    pred = fn(x)

    print("\nTRAIN", i)
    print("Exact:", np.array_equal(pred, y))
    print("Pixel match:", np.mean(pred == y))
    if not np.array_equal(pred, y):
        print("Pred:", pred.tolist())
        print("True:", y.tolist())