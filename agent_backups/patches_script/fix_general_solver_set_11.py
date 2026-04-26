from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_three_panel_priority_overlay(self, pairs, test_input):
        def fn(g):
            divider_cols = []
            for c in range(g.shape[1]):
                vals = set(int(v) for v in g[:, c])
                if len(vals) == 1 and list(vals)[0] != 0:
                    divider_cols.append(c)

            if len(divider_cols) != 2:
                return g.copy()

            c1, c2 = divider_cols
            a = g[:, :c1]
            b = g[:, c1+1:c2]
            c = g[:, c2+1:]

            if not (a.shape == b.shape == c.shape):
                return g.copy()

            out = a.copy()
            out[(out == 0) & (b != 0)] = b[(out == 0) & (b != 0)]
            out[(out == 0) & (c != 0)] = c[(out == 0) & (c != 0)]
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_three_panel_priority_overlay" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(8.2, "three_panel_priority_overlay", self._try_three_panel_priority_overlay(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 11 applied.")