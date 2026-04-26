from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_lift_inner_pattern(self, pairs, test_input):
        """
        Detect:
        - a large rectangular structure (color A, usually 2)
        - an inner sparse pattern (color B, usually 5)

        Transform:
        - extract B pattern
        - vertically compress it (remove empty rows)
        - place it above the rectangle
        """

        def fn(g):
            g = np.array(g)
            vals = [v for v in np.unique(g) if v != 0]
            if len(vals) < 2:
                return g

            # pick dominant color as container
            counts = {v: np.sum(g == v) for v in vals}
            container = max(counts, key=counts.get)

            # second color = pattern
            others = [v for v in vals if v != container]
            if not others:
                return g
            pattern_color = others[0]

            # bounding box of container
            pts = np.argwhere(g == container)
            r0, c0 = pts.min(axis=0)
            r1, c1 = pts.max(axis=0)

            # extract pattern inside bbox
            sub = g[r0:r1+1, c0:c1+1]

            pattern = (sub == pattern_color)

            # compress upward (remove empty rows)
            rows = [i for i in range(pattern.shape[0]) if np.any(pattern[i])]
            if not rows:
                return g

            compressed = pattern[rows]

            # build output
            out = np.zeros_like(g)

            # place compressed pattern ABOVE bbox
            for i in range(len(compressed)):
                for j in range(compressed.shape[1]):
                    if compressed[i, j]:
                        rr = r0 - len(compressed) + i
                        cc = c0 + j
                        if 0 <= rr < g.shape[0]:
                            out[rr, cc] = pattern_color

            # copy container as-is
            out[g == container] = container

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_lift_inner_pattern" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(9.0, "lift_inner_pattern", self._try_lift_inner_pattern(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 13 applied.")