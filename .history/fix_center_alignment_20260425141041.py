from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_center_object(self, pairs, test_input):
        def fn(g):
            bg = self._bg(g)
            coords = np.argwhere(g != bg)
            if len(coords) == 0:
                return g.copy()

            r0, c0 = coords.min(axis=0)
            r1, c1 = coords.max(axis=0)

            obj = g[r0:r1+1, c0:c1+1]

            out = np.full_like(g, bg)
            H, W = g.shape
            h, w = obj.shape

            sr = (H - h) // 2
            sc = (W - w) // 2

            out[sr:sr+h, sc:sc+w] = obj
            return out

        if self._avg_score(fn, pairs) > 0.9:
            return fn(test_input)
        return None
'''

if "_try_center_object" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(1.7, "center_object", self._try_center_object(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("Center alignment patch applied.")