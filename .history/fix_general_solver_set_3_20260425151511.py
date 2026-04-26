from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_empty_to_inward_maze_v2(self, pairs, test_input):
        """
        General empty-grid -> inward maze/frame generator.
        Learns color from training output and validates exactly.
        """
        def maze(h, w, color):
            out = np.zeros((h, w), dtype=int)
            top, bottom = 0, h - 1
            left, right = 0, w - 1
            first = True

            while top <= bottom and left <= right:
                start = left if first else max(0, left - 2)

                out[top, start:right + 1] = color
                out[top:bottom + 1, right] = color
                out[bottom, left:right + 1] = color

                if top + 2 <= bottom:
                    out[top + 2:bottom + 1, left] = color

                top += 2
                bottom -= 2
                left += 2
                right -= 2
                first = False

            return out

        colors = []
        for x, y in pairs:
            if np.any(x != 0):
                return None

            fg = [int(c) for c in np.unique(y) if int(c) != 0]
            if not fg or len(set(fg)) != 1:
                return None

            color = fg[0]
            colors.append(color)

            if not np.array_equal(maze(y.shape[0], y.shape[1], color), y):
                return None

        if len(set(colors)) != 1:
            return None

        return maze(test_input.shape[0], test_input.shape[1], colors[0])


    def _try_fill_matching_row_endpoints(self, pairs, test_input):
        """
        If a row has same nonzero color at both ends, fill between them.
        Safe because it validates exactly on training.
        """
        def fn(g):
            out = g.copy()
            for r in range(g.shape[0]):
                nz = np.argwhere(g[r] != 0).flatten()
                if len(nz) >= 2:
                    c0, c1 = int(nz[0]), int(nz[-1])
                    if g[r, c0] == g[r, c1]:
                        out[r, c0:c1 + 1] = g[r, c0]
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None
        return fn(test_input)


    def _try_divider_overlay_general(self, pairs, test_input):
        """
        Split by a solid divider row/col and overlay both halves.
        Handles general merge problems.
        """
        def split_col(g):
            for c in range(g.shape[1]):
                vals = set(int(v) for v in g[:, c])
                if len(vals) == 1 and list(vals)[0] != 0:
                    left = g[:, :c]
                    right = g[:, c + 1:]
                    if left.shape == right.shape:
                        out = np.zeros_like(left)
                        out[left != 0] = left[left != 0]
                        out[right != 0] = right[right != 0]
                        return out
            return None

        def split_row(g):
            for r in range(g.shape[0]):
                vals = set(int(v) for v in g[r, :])
                if len(vals) == 1 and list(vals)[0] != 0:
                    top = g[:r, :]
                    bot = g[r + 1:, :]
                    if top.shape == bot.shape:
                        out = np.zeros_like(top)
                        out[top != 0] = top[top != 0]
                        out[bot != 0] = bot[bot != 0]
                        return out
            return None

        for mode in [split_col, split_row]:
            ok = True
            for x, y in pairs:
                pred = mode(x)
                if pred is None or not np.array_equal(pred, y):
                    ok = False
                    break
            if ok:
                return mode(test_input)

        return None


    def _try_half_split_remap_general(self, pairs, test_input):
        """
        Split by divider, choose half matching output shape, learn color map.
        Useful when one side is extracted and recolored.
        """
        def halves(g):
            result = []
            for c in range(g.shape[1]):
                vals = set(int(v) for v in g[:, c])
                if len(vals) == 1 and list(vals)[0] != 0:
                    result.append(g[:, :c])
                    result.append(g[:, c + 1:])
            for r in range(g.shape[0]):
                vals = set(int(v) for v in g[r, :])
                if len(vals) == 1 and list(vals)[0] != 0:
                    result.append(g[:r, :])
                    result.append(g[r + 1:, :])
            return result

        learned = None

        for x, y in pairs:
            candidates = [h for h in halves(x) if h.shape == y.shape]
            found = False

            for h in candidates:
                mapping = {}
                ok = True
                for a, b in zip(h.flatten(), y.flatten()):
                    a, b = int(a), int(b)
                    if a in mapping and mapping[a] != b:
                        ok = False
                        break
                    mapping[a] = b

                if ok:
                    pred = np.vectorize(lambda z: mapping.get(int(z), int(z)))(h)
                    if np.array_equal(pred, y):
                        if learned is None:
                            learned = mapping
                        found = True
                        break

            if not found:
                return None

        for h in halves(test_input):
            try:
                pred = np.vectorize(lambda z: learned.get(int(z), int(z)))(h)
                return pred
            except Exception:
                pass

        return None


    def _try_fill_n_reading_order_general(self, pairs, test_input):
        """
        Learn output shape/color, count foreground pixels in input,
        fill that many output cells in reading order.
        """
        shapes = [y.shape for _, y in pairs]
        if len(set(shapes)) != 1:
            return None

        out_h, out_w = shapes[0]

        colors = []
        for x, y in pairs:
            fg = [int(c) for c in np.unique(y) if int(c) != 0]
            if not fg or len(set(fg)) != 1:
                return None
            colors.append(fg[0])

        if len(set(colors)) != 1:
            return None

        color = colors[0]

        def fn(g):
            n = int(np.sum(g != 0))
            out = np.zeros((out_h, out_w), dtype=g.dtype)
            k = 0
            for r in range(out_h):
                for c in range(out_w):
                    if k < n:
                        out[r, c] = color
                        k += 1
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_empty_to_inward_maze_v2" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(5.0, "empty_to_inward_maze_v2", self._try_empty_to_inward_maze_v2(pairs, test_input))\n',
    '        add(4.9, "fill_matching_row_endpoints", self._try_fill_matching_row_endpoints(pairs, test_input))\n',
    '        add(4.8, "divider_overlay_general", self._try_divider_overlay_general(pairs, test_input))\n',
    '        add(4.7, "half_split_remap_general", self._try_half_split_remap_general(pairs, test_input))\n',
    '        add(4.6, "fill_n_reading_order_general", self._try_fill_n_reading_order_general(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in s:
        s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 3 applied.")