from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_sparse_pair_expand_with_5_connectors(self, pairs, test_input):
        """
        Sparse task:
        - exactly 2 colors
        - each color appears exactly twice
        - four points form rectangle corners
        - each point expands to a 3x3 block using the opposite color,
          with the original color at the center
        - connector gaps between same-row / same-col points become 5s
        """
        def gap_positions(vals):
            vals = list(vals)
            L = len(vals)
            if L <= 0:
                return []
            if L <= 2:
                return vals

            # odd gaps: every other from start
            if L % 2 == 1:
                return vals[::2]

            # even gaps: from both sides, leaving middle opening
            half = L // 2
            left = vals[:half][::2]
            right = vals[half:][1::2]
            return left + right

        def fn(g):
            vals = [int(v) for v in np.unique(g) if int(v) != 0]
            if len(vals) != 2:
                return g.copy()

            counts = {v: int(np.sum(g == v)) for v in vals}
            if any(counts[v] != 2 for v in vals):
                return g.copy()

            pts_by_color = {}
            all_pts = []
            for color in vals:
                pts = np.argwhere(g == color)
                pts_by_color[color] = [(int(r), int(c)) for r, c in pts]
                all_pts.extend((int(r), int(c), color) for r, c in pts)

            rows = sorted(set(r for r, c, color in all_pts))
            cols = sorted(set(c for r, c, color in all_pts))

            if len(rows) != 2 or len(cols) != 2:
                return g.copy()

            # verify one point at each rectangle corner
            corner_positions = {(rows[0], cols[0]), (rows[0], cols[1]), (rows[1], cols[0]), (rows[1], cols[1])}
            actual_positions = set((r, c) for r, c, color in all_pts)
            if actual_positions != corner_positions:
                return g.copy()

            out = np.zeros_like(g)

            # expand each point into 3x3 block using the OTHER color
            for r, c, color in all_pts:
                other = [v for v in vals if v != color][0]

                for rr in range(r - 1, r + 2):
                    for cc in range(c - 1, c + 2):
                        if 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                            out[rr, cc] = other

                out[r, c] = color

            # horizontal connectors between points in same row
            for r in rows:
                row_pts = sorted([(c, color) for rr, c, color in all_pts if rr == r])
                if len(row_pts) == 2:
                    c_left = row_pts[0][0]
                    c_right = row_pts[1][0]
                    gap = range(c_left + 2, c_right - 1)
                    for cc in gap_positions(gap):
                        if 0 <= cc < g.shape[1] and out[r, cc] == 0:
                            out[r, cc] = 5

            # vertical connectors between points in same column
            for c in cols:
                col_pts = sorted([(r, color) for r, cc, color in all_pts if cc == c])
                if len(col_pts) == 2:
                    r_top = col_pts[0][0]
                    r_bot = col_pts[1][0]
                    gap = range(r_top + 2, r_bot - 1)
                    for rr in gap_positions(gap):
                        if 0 <= rr < g.shape[0] and out[rr, c] == 0:
                            out[rr, c] = 5

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_sparse_pair_expand_with_5_connectors" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(8.5, "sparse_pair_expand_with_5_connectors", self._try_sparse_pair_expand_with_5_connectors(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 12 applied.")