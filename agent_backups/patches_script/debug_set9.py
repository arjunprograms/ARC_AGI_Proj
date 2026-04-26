import json, os
import numpy as np

def fn(g):
    out = g.copy()
    vals = [int(v) for v in np.unique(g) if int(v) != 0]
    if len(vals) != 2:
        return g.copy()

    infos = []
    for color in vals:
        pts = np.argwhere(g == color)
        if len(pts) != 4:
            return g.copy()
        r0, c0 = pts.min(axis=0)
        r1, c1 = pts.max(axis=0)
        infos.append((color, r0, c0, r1, c1))

    for color, r0, c0, r1, c1 in infos:
        center_r = (r0 + r1) / 2
        center_c = (c0 + c1) / 2

        # try based on color position relative to other block
        other = [x for x in infos if x[0] != color][0]
        _, or0, oc0, or1, oc1 = other
        other_r = (or0 + or1) / 2
        other_c = (oc0 + oc1) / 2

        dr = -1 if center_r < other_r else 1
        dc = -1 if center_c < other_c else 1

        sr = r0 if dr == -1 else r1
        sc = c0 if dc == -1 else c1

        rr, cc = sr + dr, sc + dc
        while 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
            if out[rr, cc] == 0:
                out[rr, cc] = color
            rr += dr
            cc += dc

    return out

with open(os.path.join("Milestones", "C", "5c0a986e.json")) as f:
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
        print("First diffs:", diff[:20].tolist())
        print("Pred:", pred.tolist())
        print("True:", y.tolist())