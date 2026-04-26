from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = r'''
    def _try_spiral_generator(self, pairs, test_input):
        try:
            def spiral(h, w, color):
                out = np.zeros((h, w), dtype=int)
                top, bottom, left, right = 0, h-1, 0, w-1

                while top <= bottom and left <= right:
                    for c in range(left, right+1):
                        out[top, c] = color
                    top += 2

                    for r in range(top-1, bottom+1):
                        out[r, right] = color
                    right -= 2

                    if top <= bottom:
                        for c in range(right+1, left-1, -1):
                            out[bottom, c] = color
                        bottom -= 2

                    if left <= right:
                        for r in range(bottom+1, top-1, -1):
                            out[r, left] = color
                        left += 2

                return out

            # STRICT check
            for x, y in pairs:
                colors = [c for c in np.unique(y) if c != 0]
                if len(colors) != 1:
                    return None
                color = colors[0]

                if not np.array_equal(spiral(*y.shape, color), y):
                    return None

            return spiral(*pairs[0][1].shape, color)

        except:
            return None


    def _try_sparse_mask(self, pairs, test_input):
        try:
            def extract(x, color):
                bg = self._bg(x)
                out = np.zeros_like(x)

                for r in range(x.shape[0]):
                    for c in range(x.shape[1]):
                        if x[r, c] != bg:
                            neighbors = 0
                            for dr in [-1,0,1]:
                                for dc in [-1,0,1]:
                                    nr, nc = r+dr, c+dc
                                    if 0 <= nr < x.shape[0] and 0 <= nc < x.shape[1]:
                                        if x[nr, nc] != bg:
                                            neighbors += 1

                            # 🔥 keep ONLY sparse pixels
                            if neighbors <= 2:
                                out[r, c] = color

                return out

            # learn target color
            colors = []
            for x, y in pairs:
                fg = [c for c in np.unique(y) if c != 0]
                if len(fg) != 1:
                    return None
                colors.append(fg[0])

            if len(set(colors)) != 1:
                return None

            color = colors[0]

            # strict validation
            for x, y in pairs:
                if not np.array_equal(extract(x, color), y):
                    return None

            return extract(test_input, color)

        except:
            return None
'''

if "_try_spiral_generator" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(2.5, "spiral_generator", self._try_spiral_generator(pairs, test_input))\n',
    '        add(2.4, "sparse_mask", self._try_sparse_mask(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("REAL FIX APPLIED")