from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_mask_marker_to_other_color(self, pairs, test_input):
        """
        General rule:
        In input with exactly two colors including marker 5,
        output keeps the positions of 5 but recolors them to the other color.
        All other cells become 0.
        """
        def fn(g):
            vals = [int(v) for v in np.unique(g) if int(v) != 0]
            if 5 not in vals or len(vals) != 2:
                return g.copy()

            other = [v for v in vals if v != 5][0]
            out = np.zeros_like(g)
            out[g == 5] = other
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_mask_marker_to_other_color" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(6.5, "mask_marker_to_other_color", self._try_mask_marker_to_other_color(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 5 applied.")