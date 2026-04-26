import json, os
import numpy as np

def maze(h, w, color):
    out = np.zeros((h, w), dtype=int)

    top, bottom = 0, h - 1
    left, right = 0, w - 1

    while top <= bottom and left <= right:
        start = max(0, left - 2)

        out[top, start:right + 1] = color
        out[top:bottom + 1, right] = color
        out[bottom, left:right + 1] = color

        if top + 2 <= bottom:
            out[top + 2:bottom + 1, left] = color

        top += 2
        bottom -= 2
        left += 2
        right -= 2

    return out

with open(os.path.join("Milestones", "B", "28e73c20.json")) as f:
    data = json.load(f)

for i, ex in enumerate(data["train"]):
    y = np.array(ex["output"])
    pred = maze(*y.shape, 3)

    print("\nTRAIN", i)
    print("Exact:", np.array_equal(pred, y))
    print("Pixel match:", np.mean(pred == y))

    if not np.array_equal(pred, y):
        diff = np.argwhere(pred != y)
        print("First 20 diffs:", diff[:20].tolist())
        r, c = diff[0]
        print("At first diff:", "pred=", pred[r, c], "true=", y[r, c])