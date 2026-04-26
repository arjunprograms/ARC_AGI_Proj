from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_marker_ray_outward_general(self, pairs, test_input):
        """
        Shape contains one rare marker pixel inside/at edge.
        Extend that marker color outward away from the main shape bbox.
        Validates exactly on training.
        """
        def fn(g):
            vals = [int(v) for v in np.unique(g) if int(v) != 0]
            if len(vals) < 2:
                return g.copy()

            counts = {v: int(np.sum(g == v)) for v in vals}
            marker = min(counts, key=counts.get)

            pts = np.argwhere(g == marker)
            if len(pts) != 1:
                return g.copy()

            mr, mc = pts[0]
            coords = np.argwhere(g != 0)
            r0, c0 = coords.min(axis=0)
            r1, c1 = coords.max(axis=0)

            out = g.copy()

            dist_top = mr - r0
            dist_bottom = r1 - mr
            dist_left = mc - c0
            dist_right = c1 - mc

            # choose nearest bbox side; extend outward from that side
            dists = [
                (dist_top, -1, 0),
                (dist_bottom, 1, 0),
                (dist_left, 0, -1),
                (dist_right, 0, 1),
            ]
            _, dr, dc = min(dists, key=lambda x: x[0])

            rr, cc = mr + dr, mc + dc
            while 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                if out[rr, cc] == 0:
                    out[rr, cc] = marker
                rr += dr
                cc += dc

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_marker_ray_outward_general" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(6.6, "marker_ray_outward_general", self._try_marker_ray_outward_general(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 6 applied.")