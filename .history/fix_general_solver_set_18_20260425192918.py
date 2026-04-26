from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_fill_enclosed_regions(self, pairs, test_input):
        from collections import Counter

        def solve(grid):
            grid = grid.copy()
            h, w = grid.shape

            for border_color in [int(v) for v in np.unique(grid) if int(v) != 0]:
                pts = np.argwhere(grid == border_color)
                if len(pts) < 8:
                    continue

                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0)

                if r1 - r0 < 2 or c1 - c0 < 2:
                    continue

                interior = []
                for r in range(r0 + 1, r1):
                    for c in range(c0 + 1, c1):
                        v = int(grid[r, c])
                        if v not in (0, border_color):
                            interior.append(v)

                if not interior:
                    continue

                fill_color = Counter(interior).most_common(1)[0][0]

                for r in range(r0 + 1, r1):
                    for c in range(c0 + 1, c1):
                        if grid[r, c] != border_color:
                            grid[r, c] = fill_color

            return grid

        for x, y in pairs:
            if not np.array_equal(solve(x), y):
                return None

        return solve(test_input)
'''

if "_try_fill_enclosed_regions" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(9.7, "fill_enclosed_regions", self._try_fill_enclosed_regions(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace(
        "        # --- Sort and deduplicate ---",
        line + "        # --- Sort and deduplicate ---"
    )

p.write_text(s, encoding="utf-8")
print("General solver set 18 applied.")