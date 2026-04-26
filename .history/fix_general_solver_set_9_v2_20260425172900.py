from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_color_specific_diagonal_trails(self, pairs, test_input):
        """
        Two 2x2 blocks:
        color 1 extends up-left from its top-left corner.
        color 2 extends down-right from its bottom-right corner.
        Validates on training.
        """
        def fn(g):
            out = g.copy()

            if not (1 in g and 2 in g):
                return g.copy()

            for color, dr, dc in [(1, -1, -1), (2, 1, 1)]:
                pts = np.argwhere(g == color)
                if len(pts) != 4:
                    return g.copy()

                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0)

                if (r1 - r0 + 1, c1 - c0 + 1) != (2, 2):
                    return g.copy()

                sr = r0 if dr == -1 else r1
                sc = c0 if dc == -1 else c1

                rr, cc = sr + dr, sc + dc
                while 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                    if out[rr, cc] == 0:
                        out[rr, cc] = color
                    rr += dr
                    cc += dc

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_color_specific_diagonal_trails" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(7.7, "color_specific_diagonal_trails", self._try_color_specific_diagonal_trails(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 9 v2 applied.")