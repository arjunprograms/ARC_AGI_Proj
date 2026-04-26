import json, os
import numpy as np

def fn(g):
    vals = [int(v) for v in np.unique(g) if int(v) != 0]
    if len(vals) < 2:
        return g.copy()

    counts = {v: int(np.sum(g == v)) for v in vals}
    marker = min(counts, key=counts.get)

    pts = np.argwhere(g == marker)
    if len(pts) != 1:
        return g.copy()

    mr, mc = pts[0]
    coords = np.argwhere(g != 0)
    r0, c0 = coords.min(axis=0)
    r1, c1 = coords.max(axis=0)

    out = g.copy()

    dists = [
        (mr - r0, -1, 0, "up"),
        (r1 - mr, 1, 0, "down"),
        (mc - c0, 0, -1, "left"),
        (c1 - mc, 0, 1, "right"),
    ]

    _, dr, dc, direction = min(dists, key=lambda x: x[0])
    print("marker", marker, "at", (mr, mc), "bbox", (r0, c0, r1, c1), "dir", direction)

    rr, cc = mr + dr, mc + dc
    while 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
        if out[rr, cc] == 0:
            out[rr, cc] = marker
        rr += dr
        cc += dc

    return out

with open(os.path.join("Milestones", "C", "25d487eb.json")) as f:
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
        print("First diffs:", diff[:10].tolist())
        print("Pred:")
        print(pred.tolist())
        print("True:")
        print(y.tolist())