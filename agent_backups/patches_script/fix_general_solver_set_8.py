from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_crop_inside_corner_markers_recolor(self, pairs, test_input):
        """
        Four same-color markers define a rectangle.
        Crop inside the rectangle and recolor all nonzero inner cells to marker color.
        """
        def fn(g):
            vals = [int(v) for v in np.unique(g) if int(v) != 0]

            for marker in vals:
                pts = np.argwhere(g == marker)
                if len(pts) != 4:
                    continue

                rows = sorted(set(int(r) for r, c in pts))
                cols = sorted(set(int(c) for r, c in pts))

                if len(rows) != 2 or len(cols) != 2:
                    continue

                r0, r1 = rows
                c0, c1 = cols

                expected = {(r0,c0), (r0,c1), (r1,c0), (r1,c1)}
                actual = set((int(r), int(c)) for r, c in pts)

                if actual != expected:
                    continue

                inner = g[r0+1:r1, c0+1:c1]
                out = np.zeros_like(inner)
                out[inner != 0] = marker
                return out

            return g.copy()

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_crop_inside_corner_markers_recolor" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(7.5, "crop_inside_corner_markers_recolor", self._try_crop_inside_corner_markers_recolor(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 8 applied.")