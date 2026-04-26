from pathlib import Path

p = Path("ArcAgent.py")
code = p.read_text()

method = r'''
    def _try_tile_symmetry_union(self, pairs, test_input):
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
            row_ranges = get_ranges(row_divs, H)
            col_ranges = get_ranges(col_divs, W)

            for r0, r1 in row_ranges:
                for c0, c1 in col_ranges:
                    sub = grid[r0:r1, c0:c1].copy()
                    h, w = sub.shape

                    # vertical symmetry (union)
                    for i in range(h // 2):
                        for j in range(w):
                            a = sub[i, j]
                            b = sub[h-1-i, j]
                            val = a if a != 0 else b
                            if b != 0:
                                val = b
                            if a != 0:
                                val = a if b == 0 else max(a, b)
                            sub[i, j] = sub[h-1-i, j] = val

                    grid[r0:r1, c0:c1] = sub

            return grid

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

# inject method
if "_try_tile_symmetry_union" not in code:
    code = code.replace("class ArcAgent:", "class ArcAgent:\n" + method)

# register solver
line = '        add(9.4, "tile_symmetry_union", self._try_tile_symmetry_union(pairs, test_input))\n'

if line not in code:
    code = code.replace(
        '        # --- Sort and deduplicate ---',
        line + '        # --- Sort and deduplicate ---'
    )

p.write_text(code)
print("Set 16 v3 applied")