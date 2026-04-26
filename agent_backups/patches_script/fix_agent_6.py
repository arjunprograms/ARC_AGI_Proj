from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = r'''
    def _try_open_closed_object_recolor(self, pairs, test_input):
        """
        Learns different recolors for closed vs open objects.
        Helps b2862040-style tasks.
        """
        def is_closed(cells):
            if not cells or len(cells) < 4:
                return False
            r0, c0, r1, c1 = self._bbox(cells)
            h, w = r1 - r0 + 1, c1 - c0 + 1
            if h < 3 or w < 3:
                return False

            mini = np.zeros((h, w), dtype=bool)
            for r, c in cells:
                mini[r-r0, c-c0] = True

            outside = np.zeros((h, w), dtype=bool)
            q = []
            for r in range(h):
                for c in range(w):
                    if (r in [0, h-1] or c in [0, w-1]) and not mini[r, c]:
                        outside[r, c] = True
                        q.append((r, c))

            head = 0
            while head < len(q):
                r, c = q[head]
                head += 1
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < h and 0 <= nc < w and not outside[nr,nc] and not mini[nr,nc]:
                        outside[nr,nc] = True
                        q.append((nr,nc))

            return any((not mini[r,c]) and (not outside[r,c]) for r in range(h) for c in range(w))

        labels = []
        for x, y in pairs:
            if x.shape != y.shape:
                return None
            bg = self._bg(x)
            objs = self._all_objects(x, bg)
            for color, cells in objs:
                sample = next(iter(cells))
                out_color = int(y[sample])
                labels.append((is_closed(cells), int(color), out_color))

        if not labels:
            return None

        mapping = {}
        for closed, old, new in labels:
            key = (closed, old)
            if key in mapping and mapping[key] != new:
                return None
            mapping[key] = new

        def apply(g):
            bg = self._bg(g)
            out = g.copy()
            for color, cells in self._all_objects(g, bg):
                closed = is_closed(cells)
                new = mapping.get((closed, int(color)), int(color))
                for r, c in cells:
                    out[r, c] = new
            return out

        if self._avg_score(apply, pairs) > 0.95:
            return apply(test_input)
        return None


    def _try_antidiagonal_overlay_learned(self, pairs, test_input):
        """
        Learns normal color mapping off the anti-diagonal, then learns a special
        anti-diagonal overlay. Helps bcb3040b-style tasks.
        """
        try:
            row_colors = {}
            normal_map = {}

            for x, y in pairs:
                if x.shape != y.shape:
                    return None
                h, w = x.shape

                for r in range(h):
                    for c in range(w):
                        xv, yv = int(x[r,c]), int(y[r,c])
                        if c == w - 1 - r:
                            if r in row_colors and row_colors[r] != yv:
                                return None
                            row_colors[r] = yv
                        else:
                            if xv in normal_map and normal_map[xv] != yv:
                                return None
                            normal_map[xv] = yv

            if not row_colors or not normal_map:
                return None

            def apply(g):
                h, w = g.shape
                out = g.copy()
                for old, new in normal_map.items():
                    out[g == old] = new
                for r in range(h):
                    c = w - 1 - r
                    if 0 <= c < w:
                        if r in row_colors:
                            out[r, c] = row_colors[r]
                return out

            if self._avg_score(apply, pairs) > 0.95:
                return apply(test_input)
            return None
        except Exception:
            return None


    def _try_crop_recolor_main_object(self, pairs, test_input):
        """
        Crops one selected non-bg color/object and recolors it to the learned
        output foreground color. Helps sparse extraction tasks like 3de23699.
        """
        try:
            colors_to_try = set()
            target_colors = []

            for x, y in pairs:
                bg = self._bg(x)
                colors_to_try.update(int(c) for c in np.unique(x) if int(c) != bg)
                y_bg = self._bg(y)
                y_fg = [int(c) for c in np.unique(y) if int(c) != y_bg]
                if not y_fg:
                    return None
                target_colors.append(max(set(y_fg), key=y_fg.count))

            if len(set(target_colors)) != 1:
                return None
            target = target_colors[0]

            best_color = None
            for color in colors_to_try:
                def fn(g, color=color):
                    mask = (g == color)
                    if not np.any(mask):
                        return g.copy()
                    ys, xs = np.where(mask)
                    out = np.zeros((ys.max()-ys.min()+1, xs.max()-xs.min()+1), dtype=g.dtype)
                    out[mask[ys.min():ys.max()+1, xs.min():xs.max()+1]] = target
                    return out

                if self._avg_score(fn, pairs) > 0.95:
                    best_color = color
                    break

            if best_color is None:
                return None

            def apply(g):
                mask = (g == best_color)
                if not np.any(mask):
                    return g.copy()
                ys, xs = np.where(mask)
                out = np.zeros((ys.max()-ys.min()+1, xs.max()-xs.min()+1), dtype=g.dtype)
                out[mask[ys.min():ys.max()+1, xs.min():xs.max()+1]] = target
                return out

            return apply(test_input)
        except Exception:
            return None
'''

if "_try_open_closed_object_recolor" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.42, "open_closed_object_recolor", self._try_open_closed_object_recolor(pairs, test_input))\n',
    '        add(1.41, "antidiagonal_overlay_learned", self._try_antidiagonal_overlay_learned(pairs, test_input))\n',
    '        add(1.40, "crop_recolor_main_object", self._try_crop_recolor_main_object(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("Fix agent 4 applied.")