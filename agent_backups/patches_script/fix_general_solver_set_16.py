import re

with open("ArcAgent.py", "r") as f:
    code = f.read()

patch = r'''
    def _try_tile_vertical_symmetry(self, pairs, test_input):
        import numpy as np

        def find_dividers(grid):
            H, W = grid.shape

            # full rows
            row_divs = []
            for r in range(H):
                if len(set(grid[r])) == 1:
                    row_divs.append(r)

            # full cols
            col_divs = []
            for c in range(W):
                if len(set(grid[:, c])) == 1:
                    col_divs.append(c)

            return row_divs, col_divs

        def get_ranges(divs, max_len):
            divs = [-1] + divs + [max_len]
            ranges = []
            for i in range(len(divs)-1):
                a = divs[i] + 1
                b = divs[i+1]
                if a < b:
                    ranges.append((a, b))
            return ranges

        def fn(grid):
            grid = grid.copy()
            H, W = grid.shape

            row_divs, col_divs = find_dividers(grid)

            row_ranges = get_ranges(row_divs, H)
            col_ranges = get_ranges(col_divs, W)

            for r0, r1 in row_ranges:
                for c0, c1 in col_ranges:
                    sub = grid[r0:r1, c0:c1]

                    h = sub.shape[0]

                    for i in range(h // 2):
                        sub[h - 1 - i] = sub[i]

                    grid[r0:r1, c0:c1] = sub

            return grid

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

# inject method
if "_try_tile_vertical_symmetry" not in code:
    code = code.replace(
        "def make_predictions",
        patch + "\n    def make_predictions"
    )

# register solver
line = '        add(9.3, "tile_vertical_symmetry", self._try_tile_vertical_symmetry(pairs, test_input))\n'

if line not in code:
    code = code.replace(
        "# --- Sort and deduplicate ---",
        line + "        # --- Sort and deduplicate ---"
    )

with open("ArcAgent.py", "w") as f:
    f.write(code)

print("Set 16 applied")