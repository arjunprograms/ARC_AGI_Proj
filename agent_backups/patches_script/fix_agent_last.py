from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

insert = r'''
    def _try_spiral_exact(self, pairs, test_input):
        try:
            def build(h, w, color):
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

            for x, y in pairs:
                colors = [c for c in np.unique(y) if c != 0]
                if len(colors) != 1:
                    return None
                color = colors[0]

                if not np.array_equal(build(*y.shape, color), y):
                    return None

            return build(*pairs[0][1].shape, color)
        except:
            return None


    def _try_sparse_mask_exact(self, pairs, test_input):
        try:
            def make(x):
                bg = self._bg(x)
                out = np.zeros_like(x)

                # keep only pixels that are isolated (no large blocks)
                for r in range(x.shape[0]):
                    for c in range(x.shape[1]):
                        if x[r, c] != bg:
                            count = 0
                            for dr in [-1,0,1]:
                                for dc in [-1,0,1]:
                                    nr, nc = r+dr, c+dc
                                    if 0 <= nr < x.shape[0] and 0 <= nc < x.shape[1]:
                                        if x[nr, nc] != bg:
                                            count += 1
                            if count <= 2:
                                out[r, c] = 1
                return out

            for x, y in pairs:
                candidate = make(x)

                # remap to correct color
                fg = [c for c in np.unique(y) if c != 0]
                if len(fg) != 1:
                    return None
                color = fg[0]

                candidate[candidate == 1] = color

                if not np.array_equal(candidate, y):
                    return None

            test = make(test_input)
            test[test == 1] = color
            return test
        except:
            return None
'''

if "_try_spiral_exact" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

lines = [
    '        add(1.99, "spiral_exact", self._try_spiral_exact(pairs, test_input))\n',
    '        add(1.98, "sparse_mask_exact", self._try_sparse_mask_exact(pairs, test_input))\n',
]

for line in lines:
    if line.strip() not in text:
        text = text.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

path.write_text(text, encoding="utf-8")
print("LAST FIX APPLIED")