from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_move_3_toward_4(self, pairs, test_input):
        def fn(g):
            out = np.zeros_like(g)
            p3 = np.argwhere(g == 3)
            p4 = np.argwhere(g == 4)
            if len(p3) != 1 or len(p4) != 1:
                return g.copy()

            r3, c3 = p3[0]
            r4, c4 = p4[0]

            dr = 0 if r4 == r3 else (1 if r4 > r3 else -1)
            dc = 0 if c4 == c3 else (1 if c4 > c3 else -1)

            out[r3 + dr, c3 + dc] = 3
            out[r4, c4] = 4
            return out

        if self._avg_score(fn, pairs) > 0.95:
            return fn(test_input)
        return None
'''

if "_try_move_3_toward_4" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(1.88, "move_3_toward_4", self._try_move_3_toward_4(pairs, test_input))\n'
if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("dc433765 general patch applied.")