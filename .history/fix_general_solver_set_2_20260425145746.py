from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_keep_largest_object(self, pairs, test_input):
        def fn(g):
            bg = 0
            objects = self._all_objects(g, bg)
            if not objects:
                return g.copy()

            # pick largest object
            color, cells = max(objects, key=lambda x: len(x[1]))

            out = np.zeros_like(g)
            for r, c in cells:
                out[r, c] = color
            return out

        if self._avg_score(fn, pairs) > 0.9:
            return fn(test_input)
        return None


    def _try_remove_noise_colors(self, pairs, test_input):
        def fn(g):
            bg = 0
            vals, counts = np.unique(g[g != bg], return_counts=True)
            if len(vals) <= 1:
                return g.copy()

            main_color = vals[np.argmax(counts)]

            out = np.zeros_like(g)
            out[g == main_color] = main_color
            return out

        if self._avg_score(fn, pairs) > 0.9:
            return fn(test_input)
        return None


    def _try_align_to_center_mass(self, pairs, test_input):
        def fn(g):
            bg = 0
            coords = np.argwhere(g != bg)
            if len(coords) == 0:
                return g.copy()

            r_mean = int(np.mean(coords[:,0]))
            c_mean = int(np.mean(coords[:,1]))

            out = np.zeros_like(g)
            for r, c in coords:
                dr = r - r_mean
                dc = c - c_mean
                nr = g.shape[0]//2 + dr
                nc = g.shape[1]//2 + dc
                if 0 <= nr < g.shape[0] and 0 <= nc < g.shape[1]:
                    out[nr, nc] = g[r, c]
            return out

        if self._avg_score(fn, pairs) > 0.85:
            return fn(test_input)
        return None


    def _try_tile_object_horizontally(self, pairs, test_input):
        def fn(g):
            bg = 0
            coords = np.argwhere(g != bg)
            if len(coords) == 0:
                return g.copy()

            r0, c0 = coords.min(axis=0)
            r1, c1 = coords.max(axis=0)
            obj = g[r0:r1+1, c0:c1+1]

            out = np.zeros_like(g)
            h, w = obj.shape

            for i in range(0, g.shape[1], w):
                if i + w <= g.shape[1]:
                    out[0:h, i:i+w] = obj
            return out

        if self._avg_score(fn, pairs) > 0.85:
            return fn(test_input)
        return None
'''

if "_try_keep_largest_object" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(3.9, "keep_largest_object", self._try_keep_largest_object(pairs, test_input))\n',
    '        add(3.8, "remove_noise_colors", self._try_remove_noise_colors(pairs, test_input))\n',
    '        add(3.7, "align_to_center_mass", self._try_align_to_center_mass(pairs, test_input))\n',
    '        add(3.6, "tile_object_horizontally", self._try_tile_object_horizontally(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in s:
        s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 2 applied.")