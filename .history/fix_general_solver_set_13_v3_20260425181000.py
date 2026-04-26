from pathlib import Path

p = Path("ArcAgent.py")
code = p.read_text()

insert = '''

def solve_pattern_reflect(grid):
    import numpy as np
    g = np.array(grid)

    vals = [v for v in np.unique(g) if v != 0]
    if len(vals) < 2:
        return None

    counts = {v: np.sum(g == v) for v in vals}
    container = max(counts, key=counts.get)
    others = [v for v in vals if v != container]
    pattern_color = others[0]

    pts = np.argwhere(g == container)
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0)

    sub = g[r0:r1+1, c0:c1+1]
    pattern = (sub == pattern_color)

    coords = np.argwhere(pattern)
    if len(coords) == 0:
        return None

    center = coords.mean(axis=0)
    coords = coords - center
    coords = np.round(coords).astype(int)

    out = np.zeros_like(g)

    center_r = (r0 + r1) // 2
    center_c = (c0 + c1) // 2

    transforms = [
        lambda x: x,
        lambda x: np.array([[-r, c] for r,c in x]),
        lambda x: np.array([[r, -c] for r,c in x]),
        lambda x: np.array([[-r, -c] for r,c in x]),
    ]

    for T in transforms:
        tcoords = T(coords)
        for dr, dc in tcoords:
            rr = center_r + dr
            cc = center_c + dc
            if 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                out[rr, cc] = pattern_color

    out[g == container] = container
    return out
'''

# 1. insert solver safely
if "solve_pattern_reflect" not in code:
    code += insert

# 2. inject ONLY into main solve() fallback (safe anchor)
anchor = "return None"
replacement = "res = solve_pattern_reflect(grid)\n    if res is not None:\n        return res\n    return None"

# replace ONLY last occurrence
idx = code.rfind(anchor)
if idx != -1:
    code = code[:idx] + replacement + code[idx+len(anchor):]

p.write_text(code)

print("Set 13 v3 applied safely")