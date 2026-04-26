from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_bbc_staircase_v3(self, pairs, test_input):
        def fn(g):
            if g.shape[0] != 1:
                return g.copy()

            bg = self._bg(g)
            row = g[0]
            fg_vals = [int(v) for v in row if int(v) != bg]
            if not fg_vals:
                return g.copy()

            color = fg_vals[0]
            if any(v != color for v in fg_vals):
                return g.copy()

            width = g.shape[1]
            height = width // 2
            start = len(fg_vals)

            out = np.full((height, width), bg, dtype=g.dtype)
            for r in range(height):
                out[r, :min(start + r, width)] = color
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_bbc_staircase_v3" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(3.0, "bbc_staircase_v3", self._try_bbc_staircase_v3(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("bbc staircase v3 patch applied.")