from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

text = text.replace(
'''    def _score(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            return -1.0
        return float(np.mean(pred == target))''',
'''    def _score(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            return -1.0

        match = float(np.mean(pred == target))
        color_penalty = abs(len(np.unique(pred)) - len(np.unique(target))) * 0.05

        bg = self._bg(target)
        pred_bg_ratio = float(np.mean(pred == bg))
        target_bg_ratio = float(np.mean(target == bg))
        density_penalty = abs(pred_bg_ratio - target_bg_ratio)

        return match - color_penalty - density_penalty'''
)

insert = '''
    def _try_recolor_output_to_training(self, pairs, test_input):
        def recolor_fg(grid, target_color):
            bg = self._bg(grid)
            out = grid.copy()
            out[out != bg] = target_color
            return out

        target_colors = []
        for x, y in pairs:
            y_bg = self._bg(y)
            y_fg = [int(c) for c in np.unique(y) if c != y_bg]
            if len(set(y_fg)) == 1:
                target_colors.append(y_fg[0])

        if not target_colors or len(set(target_colors)) != 1:
            return None

        target = target_colors[0]

        def fn1(g):
            return recolor_fg(self._crop(g), target)

        if self._avg_score(fn1, pairs) > 0.80:
            return fn1(test_input)

        def fn2(g):
            return recolor_fg(g, target)

        if self._avg_score(fn2, pairs) > 0.80:
            return fn2(test_input)

        return None

    def _postprocess_predictions(self, predictions):
        expanded = []
        seen = set()

        for pred in predictions:
            key = (pred.shape, pred.tobytes())
            if key not in seen:
                seen.add(key)
                expanded.append(pred)

            colors = list(np.unique(pred))
            if len(colors) == 2:
                a, b = colors
                swapped = pred.copy()
                swapped[pred == a] = b
                swapped[pred == b] = a

                key2 = (swapped.shape, swapped.tobytes())
                if key2 not in seen:
                    seen.add(key2)
                    expanded.append(swapped)

        return expanded

'''

if "_try_recolor_output_to_training" not in text:
    text = text.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(1.06, "recolor_output_to_training", self._try_recolor_output_to_training(pairs, test_input))\n'

if "recolor_output_to_training" not in text.split("def make_predictions", 1)[-1]:
    marker = "        # --- Sort and deduplicate ---"
    text = text.replace(marker, line + "\n" + marker)

text = text.replace(
'''            if len(predictions) == 3:
                break''',
'''            if len(predictions) == 8:
                break'''
)

text = text.replace(
'''        if not predictions:
            predictions = [test_input.copy()]

        return predictions''',
'''        if not predictions:
            predictions = [test_input.copy()]

        predictions = self._postprocess_predictions(predictions)
        return predictions[:3]'''
)

path.write_text(text, encoding="utf-8")
print("ArcAgent.py fixed successfully.")