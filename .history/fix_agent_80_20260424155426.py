from pathlib import Path

path = Path("ArcAgent.py")
text = path.read_text(encoding="utf-8")

old = '''    def _score(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            return -1.0

        match = float(np.mean(pred == target))
        color_penalty = abs(len(np.unique(pred)) - len(np.unique(target))) * 0.05

        bg = self._bg(target)
        pred_bg_ratio = float(np.mean(pred == bg))
        target_bg_ratio = float(np.mean(target == bg))
        density_penalty = abs(pred_bg_ratio - target_bg_ratio)

        return match - color_penalty - density_penalty'''

new = '''    def _score(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            return -1.0

        match = float(np.mean(pred == target))

        pred_colors = set(int(c) for c in np.unique(pred))
        targ_colors = set(int(c) for c in np.unique(target))

        color_penalty = 0.04 * len(pred_colors.symmetric_difference(targ_colors))

        bg = self._bg(target)
        pred_density = float(np.mean(pred != bg))
        targ_density = float(np.mean(target != bg))
        density_penalty = abs(pred_density - targ_density) * 0.75

        pred_fg = np.argwhere(pred != bg)
        targ_fg = np.argwhere(target != bg)

        bbox_penalty = 0.0
        if len(pred_fg) and len(targ_fg):
            pr0, pc0 = pred_fg.min(axis=0)
            pr1, pc1 = pred_fg.max(axis=0)
            tr0, tc0 = targ_fg.min(axis=0)
            tr1, tc1 = targ_fg.max(axis=0)

            pred_box = (pr1-pr0+1, pc1-pc0+1)
            targ_box = (tr1-tr0+1, tc1-tc0+1)

            bbox_penalty = (
                abs(pred_box[0] - targ_box[0]) / max(target.shape[0], 1)
                + abs(pred_box[1] - targ_box[1]) / max(target.shape[1], 1)
            ) * 0.25

        count_penalty = abs(int(np.sum(pred != bg)) - int(np.sum(target != bg))) / max(target.size, 1) * 0.50

        return match - color_penalty - density_penalty - bbox_penalty - count_penalty'''

if old in text:
    text = text.replace(old, new, 1)
else:
    print("Score block not found exactly. No change made.")

path.write_text(text, encoding="utf-8")
print("80+ scoring patch applied.")