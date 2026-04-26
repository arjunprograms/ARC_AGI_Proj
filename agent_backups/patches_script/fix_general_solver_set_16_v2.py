from pathlib import Path

p = Path("ArcAgent.py")
code = p.read_text(encoding="utf-8")

method = r'''
    def _try_tile_vertical_symmetry(self, pairs, test_input):
        import numpy as np

        def find_dividers(grid):
            H, W = grid.shape
            row_divs = [r for r in range(H) if len(set(grid[r])) == 1]
            col_divs = [c for c in range(W) if len(set(grid[:, c])) == 1]
            return row_divs, col_divs

        def get_ranges(divs, max_len):
            divs = [-1] + divs + [max_len]
            ranges = []
            for i in range(len(divs) - 1):
                a = divs[i] + 1
                b = divs[i + 1]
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

# inject method safely BEFORE class end
if "_try_tile_vertical_symmetry" not in code:
    code = code.replace(
        "class ArcAgent:",
        "class ArcAgent:\n" + method
    )

# inject add line INSIDE make_predictions (safe anchor)
add_line = '        add(9.3, "tile_vertical_symmetry", self._try_tile_vertical_symmetry(pairs, test_input))\n'

if add_line not in code:
    code = code.replace(
        '        # --- Sort and deduplicate ---',
        add_line + '        # --- Sort and deduplicate ---'
    )

p.write_text(code, encoding="utf-8")
print("Set 16 v2 applied safely")