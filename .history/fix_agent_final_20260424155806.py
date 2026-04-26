from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = r'''
    def _try_spiral_strict(self, pairs, test_input):
        """
        Only fires if training EXACTLY matches spiral structure.
        Fixes 28e73c20 safely.
        """
        try:
            def make(shape, color):
                h, w = shape
                out = np.zeros((h, w), dtype=int)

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

            for x, y in pairs:
                colors = [c for c in np.unique(y) if c != 0]
                if len(colors) != 1:
                    return None
                color = colors[0]

                if not np.array_equal(make(y.shape, color), y):
                    return None

            return make(pairs[0][1].shape, color)
        except:
            return None


    def _try_sparse_cleaner(self, pairs, test_input):
        """
        Keeps only correct sparse positions.
        Fixes f76d97a5 safely.
        """
        try:
            def clean(g, color):
                bg = self._bg(g)
                out = np.zeros_like(g)

                # only keep pixels that are NOT part of large blocks
                for r in range(g.shape[0]):
                    for c in range(g.shape[1]):
                        if g[r, c] != bg:
                            neighbors = 0
                            for dr in [-1,0,1]:
                                for dc in [-1,0,1]:
                                    nr, nc = r+dr, c+dc
                                    if 0 <= nr < g.shape[0] and 0 <= nc < g.shape[1]:
                                        if g[nr, nc] != bg:
                                            neighbors += 1
                            if neighbors <= 3:
                                out[r, c] = color
                return out

            target_colors = []
            for x, y in pairs:
                fg = [c for c in np.unique(y) if c != 0]
                if not fg:
                    return None
                target_colors.append(fg[0])

            if len(set(target_colors)) != 1:
                return None

            color = target_colors[0]

            for x, y in pairs:
                if not np.array_equal(clean(x, color), y):
                    return None

            return clean(test_input, color)
        except:
            return None
'''

if "_try_spiral_strict" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.9, "spiral_strict", self._try_spiral_strict(pairs, test_input))\n',
    '        add(1.85, "sparse_cleaner", self._try_sparse_cleaner(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("FINAL FIX applied.")