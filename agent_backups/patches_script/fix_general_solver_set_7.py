from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_divider_overlay_recolor_general(self, pairs, test_input):
        """
        Split grid by a solid nonzero divider row/column.
        Overlay both sides with OR logic.
        Recolor all nonzero output cells to a learned output color.
        """
        def candidates(g, out_color):
            outs = []

            # horizontal divider
            for r in range(g.shape[0]):
                row_vals = set(int(v) for v in g[r, :])
                if len(row_vals) == 1 and list(row_vals)[0] != 0:
                    top = g[:r, :]
                    bot = g[r+1:, :]
                    if top.shape == bot.shape:
                        out = np.zeros_like(top)
                        out[(top != 0) | (bot != 0)] = out_color
                        outs.append(out)

            # vertical divider
            for c in range(g.shape[1]):
                col_vals = set(int(v) for v in g[:, c])
                if len(col_vals) == 1 and list(col_vals)[0] != 0:
                    left = g[:, :c]
                    right = g[:, c+1:]
                    if left.shape == right.shape:
                        out = np.zeros_like(left)
                        out[(left != 0) | (right != 0)] = out_color
                        outs.append(out)

            return outs

        # learn output color
        colors = []
        for x, y in pairs:
            fg = [int(v) for v in np.unique(y) if int(v) != 0]
            if not fg or len(set(fg)) != 1:
                return None
            colors.append(fg[0])

        if len(set(colors)) != 1:
            return None

        out_color = colors[0]

        for x, y in pairs:
            if not any(np.array_equal(c, y) for c in candidates(x, out_color)):
                return None

        test_candidates = candidates(test_input, out_color)
        return test_candidates[0] if test_candidates else None
'''

if "_try_divider_overlay_recolor_general" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(7.2, "divider_overlay_recolor_general", self._try_divider_overlay_recolor_general(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 7 applied.")