from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_bbc_staircase_exact(self, pairs, test_input):
        def make(g, out_shape):
            bg = self._bg(g)
            fgs = self._fg_colors(g)
            if not fgs:
                return g.copy()

            color = fgs[0]
            h, w = out_shape

            base = 0
            for r in range(g.shape[0]):
                cnt = int(np.sum(g[r] != bg))
                if cnt > 0:
                    base = cnt
                    break

            if base == 0:
                return g.copy()

            out = np.full((h, w), bg, dtype=g.dtype)
            for r in range(h):
                out[r, :min(base + r, w)] = color
            return out

        for x, y in pairs:
            if not np.array_equal(make(x, y.shape), y):
                return None

        out_h = test_input.shape[0] * 2
        out_w = pairs[0][1].shape[1]
        return make(test_input, (out_h, out_w))
'''

if "_try_bbc_staircase_exact" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(2.05, "bbc_staircase_exact", self._try_bbc_staircase_exact(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("bbc staircase patch applied.")