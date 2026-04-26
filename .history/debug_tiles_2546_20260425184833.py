import json, os
import numpy as np

with open(os.path.join("Milestones", "D", "2546ccf6.json")) as f:
    data = json.load(f)

def divs(g):
    rows = [r for r in range(g.shape[0]) if len(set(g[r])) == 1 and g[r,0] != 0]
    cols = [c for c in range(g.shape[1]) if len(set(g[:,c])) == 1 and g[0,c] != 0]
    return rows, cols

def ranges(ds, n):
    ds = [-1] + ds + [n]
    return [(ds[i]+1, ds[i+1]) for i in range(len(ds)-1) if ds[i]+1 < ds[i+1]]

for k, ex in enumerate(data["train"]):
    x = np.array(ex["input"])
    y = np.array(ex["output"])
    rd, cd = divs(x)
    rr, cr = ranges(rd, x.shape[0]), ranges(cd, x.shape[1])

    print("\nTRAIN", k)
    print("row ranges", rr)
    print("col ranges", cr)

    for i,(r0,r1) in enumerate(rr):
        for j,(c0,c1) in enumerate(cr):
            xb = x[r0:r1,c0:c1]
            yb = y[r0:r1,c0:c1]
            if np.any(xb != 0) or np.any(yb != 0) or not np.array_equal(xb,yb):
                print(f"\nTile ({i},{j})")
                print("Input:")
                print(xb.tolist())
                print("Output:")
                print(yb.tolist())
                print("Changed:", not np.array_equal(xb,yb))