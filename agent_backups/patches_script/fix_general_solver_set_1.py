from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_empty_to_spiral_maze(self, pairs, test_input):
        def spiral(h, w, color):
            out = np.zeros((h, w), dtype=int)
            top, bottom, left, right = 0, h - 1, 0, w - 1

            while top <= bottom and left <= right:
                out[top, left:right+1] = color
                top += 2

                out[top-1:bottom+1, right] = color
                right -= 2

                if top <= bottom:
                    out[bottom, left:right+2] = color
                    bottom -= 2

                if left <= right:
                    out[top-1:bottom+2, left] = color
                    left += 2

            return out

        colors = []
        for x, y in pairs:
            if np.any(x != 0):
                return None
            fg = [int(c) for c in np.unique(y) if int(c) != 0]
            if len(set(fg)) != 1:
                return None
            color = fg[0]
            colors.append(color)

            if not np.array_equal(spiral(y.shape[0], y.shape[1], color), y):
                return None

        if len(set(colors)) != 1:
            return None

        return spiral(test_input.shape[0], test_input.shape[1], colors[0])


    def _try_one_row_growing_staircase(self, pairs, test_input):
        def fn(g):
            if g.shape[0] != 1:
                return g.copy()

            bg = 0
            row = g[0]
            fg_vals = [int(v) for v in row if int(v) != bg]
            if not fg_vals:
                return g.copy()

            color = fg_vals[0]
            if any(v != color for v in fg_vals):
                return g.copy()

            width = g.shape[1]
            height = width // 2
            start = len(fg_vals)

            out = np.full((height, width), bg, dtype=g.dtype)
            for r in range(height):
                out[r, :min(start + r, width)] = color
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)


    def _try_single_pixel_move_toward_anchor(self, pairs, test_input):
        def fn(g):
            colors = [int(c) for c in np.unique(g) if int(c) != 0]
            if len(colors) != 2:
                return g.copy()

            positions = {}
            for color in colors:
                pts = np.argwhere(g == color)
                if len(pts) != 1:
                    return g.copy()
                positions[color] = tuple(pts[0])

            # anchor = color that stays fixed across training
            moving_color = None
            anchor_color = None

            for c in colors:
                stays = True
                moves = True
                for x, y in pairs:
                    px = np.argwhere(x == c)
                    py = np.argwhere(y == c)
                    if len(px) != 1 or len(py) != 1:
                        return g.copy()
                    if tuple(px[0]) != tuple(py[0]):
                        stays = False
                    if tuple(px[0]) == tuple(py[0]):
                        moves = False
                if stays:
                    anchor_color = c
                if moves:
                    moving_color = c

            if moving_color is None or anchor_color is None:
                return g.copy()

            r, c = positions[moving_color]
            ar, ac = positions[anchor_color]

            dr = 0 if ar == r else (1 if ar > r else -1)
            dc = 0 if ac == c else (1 if ac > c else -1)

            out = np.zeros_like(g)
            out[ar, ac] = anchor_color
            out[r + dr, c + dc] = moving_color
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)


    def _try_project_diagonal_tails_from_blocks(self, pairs, test_input):
        def fn(g):
            bg = 0
            out = g.copy()
            rows, cols = g.shape

            for color, cells in self._all_objects(g, bg):
                if len(cells) < 4:
                    continue

                r0, c0, r1, c1 = self._bbox(cells)

                # If block is upper-right, tail grows up-left.
                # If lower-left, tail grows down-right.
                cr, cc = (r0 + r1) / 2, (c0 + c1) / 2
                gr, gc = rows / 2, cols / 2

                if cr < gr and cc > gc:
                    starts = [(r0, c0)]
                    dr, dc = -1, -1
                elif cr > gr and cc < gc:
                    starts = [(r1, c1)]
                    dr, dc = 1, 1
                else:
                    continue

                for sr, sc in starts:
                    rr, cc2 = sr + dr, sc + dc
                    while 0 <= rr < rows and 0 <= cc2 < cols:
                        if out[rr, cc2] == bg:
                            out[rr, cc2] = color
                        rr += dr
                        cc2 += dc

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)


    def _try_vertical_ray_from_special_pixel(self, pairs, test_input):
        def fn(g):
            bg = 0
            counts = Counter(int(v) for v in g.flatten() if int(v) != bg)
            if len(counts) < 2:
                return g.copy()

            special = counts.most_common()[-1][0]
            line_color = counts.most_common(1)[0][0]

            pts = np.argwhere(g == special)
            if len(pts) != 1:
                return g.copy()

            r, c = pts[0]
            out = g.copy()
            out[:r, c] = line_color
            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_empty_to_spiral_maze" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(4.5, "empty_to_spiral_maze", self._try_empty_to_spiral_maze(pairs, test_input))\n',
    '        add(4.4, "one_row_growing_staircase", self._try_one_row_growing_staircase(pairs, test_input))\n',
    '        add(4.3, "single_pixel_move_toward_anchor", self._try_single_pixel_move_toward_anchor(pairs, test_input))\n',
    '        add(4.2, "project_diagonal_tails_from_blocks", self._try_project_diagonal_tails_from_blocks(pairs, test_input))\n',
    '        add(4.1, "vertical_ray_from_special_pixel", self._try_vertical_ray_from_special_pixel(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in s:
        s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 1 applied.")