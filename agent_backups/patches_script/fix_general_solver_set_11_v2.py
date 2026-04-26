from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_three_panel_priority_overlay_v2(self, pairs, test_input):
        def fn(g):
            H, W = g.shape

            # Try every possible equal-width 3-panel layout:
            # panel | divider | panel | divider | panel
            for panel_w in range(1, W):
                total = panel_w * 3 + 2
                if total != W:
                    continue

                c1 = panel_w
                c2 = panel_w * 2 + 1

                if c2 >= W:
                    continue

                col1 = g[:, c1]
                col2 = g[:, c2]

                if not (np.all(col1 == col1[0]) and np.all(col2 == col2[0])):
                    continue
                if int(col1[0]) == 0 or int(col2[0]) == 0:
                    continue
                if int(col1[0]) != int(col2[0]):
                    continue

                a = g[:, :c1]
                b = g[:, c1+1:c2]
                c = g[:, c2+1:]

                if not (a.shape == b.shape == c.shape):
                    continue

                out = a.copy()
                mask_b = (out == 0) & (b != 0)
                out[mask_b] = b[mask_b]

                mask_c = (out == 0) & (c != 0)
                out[mask_c] = c[mask_c]

                return out

            return g.copy()

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_three_panel_priority_overlay_v2" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(8.3, "three_panel_priority_overlay_v2", self._try_three_panel_priority_overlay_v2(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 11 v2 applied.")