import json, os
import numpy as np

def find_dividers(grid):
    H, W = grid.shape
    row_divs = [r for r in range(H) if len(set(grid[r])) == 1 and grid[r,0] != 0]
    col_divs = [c for c in range(W) if len(set(grid[:, c])) == 1 and grid[0,c] != 0]
    return row_divs, col_divs

def get_ranges(divs, max_len):
    divs = [-1] + divs + [max_len]
    return [(divs[i]+1, divs[i+1]) for i in range(len(divs)-1) if divs[i]+1 < divs[i+1]]

def fn(grid):
    grid = grid.copy()
    H, W = grid.shape
    row_divs, col_divs = find_dividers(grid)
    print("row_divs:", row_divs, "col_divs:", col_divs)

    row_ranges = get_ranges(row_divs, H)
    col_ranges = get_ranges(col_divs, W)
    print("row_ranges:", row_ranges, "col_ranges:", col_ranges)

    for r0, r1 in row_ranges:
        for c0, c1 in col_ranges:
            sub = grid[r0:r1, c0:c1]
            h = sub.shape[0]
            for i in range(h // 2):
                sub[h - 1 - i] = sub[i]
            grid[r0:r1, c0:c1] = sub

    return grid

with open(os.path.join("Milestones", "D", "2546ccf6.json")) as f:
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
        print("First diffs:", diff[:40].tolist())
        print("Pred:")
        print(pred.tolist())
        print("True:")
        print(y.tolist())