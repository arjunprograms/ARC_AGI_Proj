import re

with open("ArcAgent.py", "r") as f:
    code = f.read()

patch = r"""
    def solve_symmetry_fill(self, x):
        import numpy as np

        x = np.array(x)
        h, w = x.shape
        out = x.copy()

        visited = set()

        def bfs(si, sj):
            stack = [(si, sj)]
            comp = []
            while stack:
                i, j = stack.pop()
                if (i, j) in visited:
                    continue
                if x[i, j] != 8:
                    continue
                visited.add((i, j))
                comp.append((i, j))
                for di, dj in [(1,0),(-1,0),(0,1),(0,-1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < h and 0 <= nj < w:
                        stack.append((ni, nj))
            return comp

        # find 8 regions
        regions = []
        for i in range(h):
            for j in range(w):
                if x[i, j] == 8 and (i, j) not in visited:
                    regions.append(bfs(i, j))

        for region in regions:
            rows = [i for i, j in region]
            cols = [j for i, j in region]
            r0, r1 = min(rows), max(rows)
            c0, c1 = min(cols), max(cols)

            sub = x[r0:r1+1, c0:c1+1].copy()

            # interior mask (ignore border 8)
            mask = (sub != 8)

            ys, xs = np.where(sub == 2)

            for y, x0 in zip(ys, xs):
                # mirror positions
                positions = [
                    (y, x0),
                    (y, sub.shape[1]-1-x0),
                    (sub.shape[0]-1-y, x0),
                    (sub.shape[0]-1-y, sub.shape[1]-1-x0)
                ]
                for yy, xx in positions:
                    if sub[yy, xx] == 0:
                        sub[yy, xx] = 2

            out[r0:r1+1, c0:c1+1] = sub

        return out
"""

# inject before return
code = code.replace("return x", patch + "\n        return x")

with open("ArcAgent.py", "w") as f:
    f.write(code)

print("Set 14 applied")