from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = '''
    def _try_primitive_then_color_map(self, pairs, test_input):
        """
        Try each geometric primitive first, then learn a consistent color map.
        This catches cases where the shape transform is right but colors must be
        remapped afterward, including remapping foreground to 0.
        """
        try:
            for prim_name, prim in self._primitives():
                mapping = {}
                ok = True

                for x, y in pairs:
                    px = prim(x)
                    if px.shape != y.shape:
                        ok = False
                        break

                    for a, b in zip(px.flatten(), y.flatten()):
                        a, b = int(a), int(b)
                        if a in mapping and mapping[a] != b:
                            ok = False
                            break
                        mapping[a] = b

                    if not ok:
                        break

                if ok and mapping:
                    def apply(g, prim=prim, mapping=mapping):
                        pg = prim(g)
                        out = pg.copy()
                        for old, new in mapping.items():
                            out[pg == old] = new
                        return out

                    if self._avg_score(apply, pairs) > 0.95:
                        return apply(test_input)

            return None
        except Exception:
            return None

    def _try_spiral_fill_strict(self, pairs, test_input):
        """
        Construct rectangular spiral/path outputs like 28e73c20.
        Fires only if it exactly reproduces all training outputs.
        """
        try:
            def make_spiral(shape, color, dtype):
                h, w = shape
                out = np.zeros((h, w), dtype=dtype)

                top, bottom = 0, h - 1
                left, right = 0, w - 1

                while top <= bottom and left <= right:
                    for c in range(left, right + 1):
                        out[top, c] = color
                    top += 2

                    for r in range(top - 1, bottom + 1):
                        out[r, right] = color
                    right -= 2

                    if top <= bottom:
                        for c in range(right + 1, left - 1, -1):
                            out[bottom, c] = color
                        bottom -= 2

                    if left <= right:
                        for r in range(bottom + 1, top - 1, -1):
                            out[r, left] = color
                        left += 2

                return out

            out_shapes = [y.shape for _, y in pairs]
            if len(set(out_shapes)) != 1:
                return None

            target_shape = out_shapes[0]

            colors = []
            for x, y in pairs:
                fg = [int(c) for c in np.unique(y) if c != 0]
                if not fg:
                    return None
                colors.append(Counter(fg).most_common(1)[0][0])

            if len(set(colors)) != 1:
                return None

            color = colors[0]

            for x, y in pairs:
                pred = make_spiral(y.shape, color, x.dtype)
                if not np.array_equal(pred, y):
                    return None

            return make_spiral(target_shape, color, test_input.dtype)
        except Exception:
            return None

    def _try_diagonal_seed_lines_strict(self, pairs, test_input):
        """
        Draw diagonal rays from seed pixels. Useful for constructive diagonal
        expansion tasks like 623ea044. Only fires if training pairs match.
        """
        try:
            def draw(g):
                bg = self._bg(g)
                out = np.full_like(g, bg)
                rows, cols = g.shape

                seeds = []
                for r in range(rows):
                    for c in range(cols):
                        if g[r, c] != bg:
                            seeds.append((r, c, int(g[r, c])))

                if not seeds:
                    return g.copy()

                for r, c, color in seeds:
                    for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                        rr, cc = r, c
                        while 0 <= rr < rows and 0 <= cc < cols:
                            out[rr, cc] = color
                            rr += dr
                            cc += dc

                return out

            if self._avg_score(draw, pairs) > 0.90:
                return draw(test_input)

            return None
        except Exception:
            return None
'''

if "_try_primitive_then_color_map" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.21, "primitive_then_color_map", self._try_primitive_then_color_map(pairs, test_input))\n',
    '        add(1.20, "spiral_fill_strict", self._try_spiral_fill_strict(pairs, test_input))\n',
    '        add(1.19, "diagonal_seed_lines_strict", self._try_diagonal_seed_lines_strict(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("Second fix applied.")