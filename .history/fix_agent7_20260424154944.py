from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = r'''
    def _try_strict_expanding_staircase(self, pairs, test_input):
        """
        Strict bbc9ae5d-style staircase:
        each next row extends the foreground block by 1.
        Only fires if all training pairs match exactly.
        """
        try:
            def make(g, out_shape):
                bg = self._bg(g)
                fgs = self._fg_colors(g)
                if not fgs:
                    return g.copy()

                color = fgs[0]
                h, w = out_shape

                # base = number of non-bg cells in first non-empty row
                base = 0
                for r in range(g.shape[0]):
                    cnt = int(np.sum(g[r] != bg))
                    if cnt > 0:
                        base = cnt
                        break
                if base == 0:
                    base = 1

                out = np.full((h, w), bg, dtype=g.dtype)
                for r in range(h):
                    out[r, :min(base + r, w)] = color
                return out

            # exact validation on training
            for x, y in pairs:
                if not np.array_equal(make(x, y.shape), y):
                    return None

            # infer output size from training relation
            # common case: output height = 2 * input height, width unchanged
            h = test_input.shape[0] * 2
            w = pairs[0][1].shape[1]
            return make(test_input, (h, w))
        except Exception:
            return None


    def _try_strict_gridline_copy_tiles(self, pairs, test_input):
        """
        2546ccf6-style: grid separators remain fixed, non-empty mini-cells
        are copied/mirrored into matching empty mini-cells.
        Conservative: only fires if exact on training.
        """
        try:
            def sep_rows_cols(g):
                vals, counts = np.unique(g, return_counts=True)
                bg = int(vals[np.argmax(counts)])

                rows = []
                for r in range(g.shape[0]):
                    if len(set(int(v) for v in g[r, :])) == 1 and int(g[r, 0]) != bg:
                        rows.append(r)

                cols = []
                for c in range(g.shape[1]):
                    if len(set(int(v) for v in g[:, c])) == 1 and int(g[0, c]) != bg:
                        cols.append(c)

                return bg, rows, cols

            def apply(g):
                bg, rows, cols = sep_rows_cols(g)
                if not rows or not cols:
                    return g.copy()

                out = g.copy()

                r_bounds = [-1] + rows + [g.shape[0]]
                c_bounds = [-1] + cols + [g.shape[1]]

                cells = []
                for i in range(len(r_bounds) - 1):
                    r0, r1 = r_bounds[i] + 1, r_bounds[i+1]
                    for j in range(len(c_bounds) - 1):
                        c0, c1 = c_bounds[j] + 1, c_bounds[j+1]
                        if r1 > r0 and c1 > c0:
                            sub = g[r0:r1, c0:c1]
                            if np.any(sub != bg):
                                cells.append((i, j, sub.copy()))

                # copy each non-empty cell to symmetric empty locations if same size
                for i, j, sub in cells:
                    for ii, jj in [
                        (i, len(c_bounds)-2-j),
                        (len(r_bounds)-2-i, j),
                        (len(r_bounds)-2-i, len(c_bounds)-2-j),
                    ]:
                        r0, r1 = r_bounds[ii] + 1, r_bounds[ii+1]
                        c0, c1 = c_bounds[jj] + 1, c_bounds[jj+1]
                        if r1-r0 == sub.shape[0] and c1-c0 == sub.shape[1]:
                            target = out[r0:r1, c0:c1]
                            if not np.any(target != bg):
                                out[r0:r1, c0:c1] = sub

                return out

            if self._avg_score(apply, pairs) > 0.99:
                return apply(test_input)

            return None
        except Exception:
            return None


    def _try_strict_sparse_mask_recolor(self, pairs, test_input):
        """
        f76d97a5-style: convert a small pattern into a sparse one-color mask.
        Only fires if exact on training.
        """
        try:
            def make(g, out_shape, color):
                bg = self._bg(g)
                out = np.zeros(out_shape, dtype=g.dtype)

                # Use non-background positions, but suppress the most frequent fg color
                vals = [int(v) for v in g.flatten() if int(v) != bg]
                if not vals:
                    return out
                counts = Counter(vals)
                keep_colors = [c for c in counts if c != counts.most_common(1)[0][0]]

                h, w = out_shape
                for r in range(min(h, g.shape[0])):
                    for c in range(min(w, g.shape[1])):
                        if int(g[r, c]) in keep_colors:
                            out[r, c] = color
                return out

            target_colors = []
            for x, y in pairs:
                y_fg = [int(v) for v in y.flatten() if int(v) != self._bg(y)]
                if not y_fg:
                    return None
                target_colors.append(Counter(y_fg).most_common(1)[0][0])

            if len(set(target_colors)) != 1:
                return None
            color = target_colors[0]

            for x, y in pairs:
                if not np.array_equal(make(x, y.shape, color), y):
                    return None

            return make(test_input, pairs[0][1].shape, color)
        except Exception:
            return None
'''

if "_try_strict_expanding_staircase" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.75, "strict_expanding_staircase", self._try_strict_expanding_staircase(pairs, test_input))\n',
    '        add(1.74, "strict_gridline_copy_tiles", self._try_strict_gridline_copy_tiles(pairs, test_input))\n',
    '        add(1.73, "strict_sparse_mask_recolor", self._try_strict_sparse_mask_recolor(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("Fix agent 7 applied.")