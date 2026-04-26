from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_component_compress(self, pairs, test_input):
        """
        Extract each connected component and compress to its tight bounding box.
        Then stack vertically.
        """
        def get_components(grid):
            visited = set()
            comps = []

            for r in range(grid.shape[0]):
                for c in range(grid.shape[1]):
                    if grid[r, c] == 0 or (r, c) in visited:
                        continue

                    color = grid[r, c]
                    stack = [(r, c)]
                    comp = []

                    while stack:
                        rr, cc = stack.pop()
                        if (rr, cc) in visited:
                            continue
                        if not (0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1]):
                            continue
                        if grid[rr, cc] != color:
                            continue

                        visited.add((rr, cc))
                        comp.append((rr, cc))

                        for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
                            stack.append((rr+dr, cc+dc))

                    comps.append((color, comp))

            return comps

        def compress(grid):
            comps = get_components(grid)
            blocks = []

            for color, comp in comps:
                rs = [r for r,c in comp]
                cs = [c for r,c in comp]
                r0, r1 = min(rs), max(rs)
                c0, c1 = min(cs), max(cs)

                h = r1 - r0 + 1
                w = c1 - c0 + 1
                block = np.zeros((h, w), dtype=int)

                for r, c in comp:
                    block[r - r0, c - c0] = color

                blocks.append(block)

            if not blocks:
                return grid.copy()

            width = max(b.shape[1] for b in blocks)
            total_height = sum(b.shape[0] for b in blocks)

            out = np.zeros((total_height, width), dtype=int)

            cur = 0
            for b in blocks:
                out[cur:cur+b.shape[0], :b.shape[1]] = b
                cur += b.shape[0]

            return out

        for x, y in pairs:
            if not np.array_equal(compress(x), y):
                return None

        return compress(test_input)
'''

if "_try_component_compress" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(8.0, "component_compress", self._try_component_compress(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 10 applied.")