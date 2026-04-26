from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_two_blocks_diagonal_trails(self, pairs, test_input):
        """
        Two colored 2x2 blocks. Each color extends a diagonal trail:
        upper/right block extends up-left, lower/left block extends down-right.
        Validates on training.
        """
        def fn(g):
            out = g.copy()
            vals = [int(v) for v in np.unique(g) if int(v) != 0]
            if len(vals) != 2:
                return g.copy()

            infos = []
            for color in vals:
                pts = np.argwhere(g == color)
                if len(pts) != 4:
                    return g.copy()
                r0, c0 = pts.min(axis=0)
                r1, c1 = pts.max(axis=0)
                if (r1-r0+1, c1-c0+1) != (2,2):
                    return g.copy()
                infos.append((color, r0, c0, r1, c1))

            # decide by block center: upper block gets up-left, lower block gets down-right
            infos.sort(key=lambda t: (t[1]+t[3]) / 2)

            upper = infos[0]
            lower = infos[1]

            def draw(color, r, c, dr, dc):
                rr, cc = r + dr, c + dc
                while 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                    if out[rr, cc] == 0:
                        out[rr, cc] = color
                    rr += dr
                    cc += dc

            # upper block: from top-left corner, go up-left
            color, r0, c0, r1, c1 = upper
            draw(color, r0, c0, -1, -1)

            # lower block: from bottom-right corner, go down-right
            color, r0, c0, r1, c1 = lower
            draw(color, r1, c1, 1, 1)

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_two_blocks_diagonal_trails" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(7.6, "two_blocks_diagonal_trails", self._try_two_blocks_diagonal_trails(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 9 applied.")