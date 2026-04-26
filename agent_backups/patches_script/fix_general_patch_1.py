from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_sparse_filter_general(self, pairs, test_input):
        def fn(g):
            bg = self._bg(g)
            out = np.full_like(g, bg)
            for r in range(g.shape[0]):
                for c in range(g.shape[1]):
                    if g[r, c] != bg:
                        n = 0
                        for dr in [-1, 0, 1]:
                            for dc in [-1, 0, 1]:
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < g.shape[0] and 0 <= nc < g.shape[1]:
                                    if g[nr, nc] != bg:
                                        n += 1
                        if n <= 3:
                            out[r, c] = g[r, c]
            return out

        if self._avg_score(fn, pairs) > 0.85:
            return fn(test_input)
        return None


    def _try_vertical_line_from_marker(self, pairs, test_input):
        def fn(g):
            bg = self._bg(g)
            counts = Counter(int(v) for v in g.flatten() if int(v) != bg)
            if len(counts) < 2:
                return g.copy()

            marker = counts.most_common()[-1][0]
            line_color = counts.most_common(1)[0][0]

            out = np.full_like(g, bg)
            rows, cols = g.shape

            for r in range(rows):
                for c in range(cols):
                    if int(g[r, c]) == marker:
                        out[:, c] = line_color
                        out[r, c] = marker
            return out

        if self._avg_score(fn, pairs) > 0.85:
            return fn(test_input)
        return None


    def _try_expanding_staircase_general(self, pairs, test_input):
        def fn(g):
            bg = self._bg(g)
            fgs = self._fg_colors(g)
            if not fgs:
                return g.copy()

            color = fgs[0]
            h = g.shape[0] * 2
            w = g.shape[1] * 2

            # learn from outputs if available
            if pairs:
                w = pairs[0][1].shape[1]

            base = 1
            for r in range(g.shape[0]):
                cnt = int(np.sum(g[r] != bg))
                if cnt:
                    base = cnt
                    break

            out = np.full((h, w), bg, dtype=g.dtype)
            for r in range(h):
                out[r, :min(base + r, w)] = color
            return out

        if self._avg_score(fn, pairs) > 0.85:
            return fn(test_input)
        return None


    def _try_diagonal_tails_general(self, pairs, test_input):
        def fn(g):
            bg = self._bg(g)
            out = g.copy()
            rows, cols = g.shape

            for color, cells in self._all_objects(g, bg):
                r0, c0, r1, c1 = self._bbox(cells)
                cr, cc = (r0 + r1) / 2, (c0 + c1) / 2
                gr, gc = rows / 2, cols / 2

                dr = -1 if cr < gr else 1
                dc = -1 if cc < gc else 1

                for sr, sc in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]:
                    rr, cc2 = sr + dr, sc + dc
                    while 0 <= rr < rows and 0 <= cc2 < cols:
                        if out[rr, cc2] == bg:
                            out[rr, cc2] = color
                        rr += dr
                        cc2 += dc

            return out

        if self._avg_score(fn, pairs) > 0.80:
            return fn(test_input)
        return None
'''

if "_try_sparse_filter_general" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.62, "sparse_filter_general", self._try_sparse_filter_general(pairs, test_input))\n',
    '        add(1.61, "vertical_line_from_marker", self._try_vertical_line_from_marker(pairs, test_input))\n',
    '        add(1.60, "expanding_staircase_general", self._try_expanding_staircase_general(pairs, test_input))\n',
    '        add(1.59, "diagonal_tails_general", self._try_diagonal_tails_general(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in s:
        s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General patch 1 applied.")