from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_bbc_staircase_v2(self, pairs, test_input):
        def fn(g):
            if g.ndim != 2 or g.shape[0] != 1:
                return g.copy()

            bg = self._bg(g)
            vals = [int(v) for v in g[0] if int(v) != bg]
            if not vals:
                return g.copy()

            color = vals[0]
            if any(v != color for v in vals):
                return g.copy()

            width = g.shape[1]
            start = len(vals)
            out_h = width - start - 3
            if out_h <= 0:
                return g.copy()

            out = np.full((out_h, width), bg, dtype=g.dtype)
            for r in range(out_h):
                out[r, :min(start + r, width)] = color
            return out

        if self._avg_score(fn, pairs) > 0.99:
            return fn(test_input)
        return None
'''

if "_try_bbc_staircase_v2" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(2.2, "bbc_staircase_v2", self._try_bbc_staircase_v2(pairs, test_input))\n'
if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("bbc staircase v2 patch applied.")