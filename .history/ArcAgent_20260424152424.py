import numpy as np
from collections import Counter, defaultdict
from itertools import product as iproduct
from ArcProblem import ArcProblem

class ArcAgent:
    def __init__(self):
        self.name = "ArcSpecialist_v2.0"

    # =========================================================================
    # UTILITIES (FIXED & OPTIMIZED)
    # =========================================================================

    def _bg(self, grid: np.ndarray) -> int:
        vals, counts = np.unique(grid, return_counts=True)
        return int(vals[np.argmax(counts)])

    def _fg_colors(self, grid: np.ndarray) -> list:
        bg = self._bg(grid)
        return [int(c) for c in np.unique(grid) if c != bg]

    def _crop(self, grid: np.ndarray, bg=None) -> np.ndarray:
        if bg is None:
            bg = self._bg(grid)
        ys, xs = np.where(grid != bg)
        if len(ys) == 0:
            return grid.copy()
        return grid[ys.min():ys.max()+1, xs.min():xs.max()+1].copy()

    def _score(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            return -1.0
        return float(np.mean(pred == target))

    def _avg_score(self, fn, pairs) -> float:
        try:
            scores = [self._score(fn(x), y) for x, y in pairs]
            return float(np.mean(scores)) if scores else -1.0
        except Exception:
            return -1.0

    def _connected_components(self, grid: np.ndarray, color: int, diagonal=False):
        visited = np.zeros_like(grid, dtype=bool)
        components = []
        dirs = [(-1,0),(1,0),(0,-1),(0,1)]
        if diagonal:
            dirs += [(-1,-1),(-1,1),(1,-1),(1,1)]
        rows, cols = grid.shape
        for r in range(rows):
            for c in range(cols):
                if grid[r,c] == color and not visited[r,c]:
                    comp = set()
                    stack = [(r,c)]
                    while stack:
                        cr, cc = stack.pop()
                        if cr < 0 or cr >= rows or cc < 0 or cc >= cols:
                            continue
                        if visited[cr,cc] or grid[cr,cc] != color:
                            continue
                        visited[cr,cc] = True
                        comp.add((cr,cc))
                        for dr, dc in dirs:
                            stack.append((cr+dr, cc+dc))
                    components.append(comp)
        return components

    def _all_objects(self, grid: np.ndarray, bg=None):
        if bg is None:
            bg = self._bg(grid)
        objects = []
        for color in np.unique(grid):
            if color == bg:
                continue
            for comp in self._connected_components(grid, int(color)):
                objects.append((int(color), comp))
        return objects

    def _bbox(self, cells):
        rows = [r for r, c in cells]
        cols = [c for r, c in cells]
        return min(rows), min(cols), max(rows), max(cols)

    def _extract_subgrid(self, grid, cells, bg=0):
        r0, c0, r1, c1 = self._bbox(cells)
        sub = np.full((r1-r0+1, c1-c0+1), bg, dtype=grid.dtype)
        for r, c in cells:
            sub[r-r0, c-c0] = grid[r, c]
        return sub

    # =========================================================================
    # ADVANCED SOLVERS (FOR MILESTONES C & D)
    # =========================================================================

    def _try_bridge_path(self, pairs, test_input):
        """Draws a path between two anchor points using a new bridge color."""
        input_colors = set()
        for x, _ in pairs: input_colors.update(np.unique(x))
        output_colors = set()
        for _, y in pairs: output_colors.update(np.unique(y))
        bridge_c = list(output_colors - input_colors)
        if not bridge_c: return None
        bc = bridge_c[0]

        def draw(grid):
            bg = self._bg(grid)
            fgs = self._fg_colors(grid)
            if len(fgs) < 2: return grid
            # Logic for drawing diagonal/axial paths between first two foreground pixels
            p1 = list(zip(*np.where(grid == fgs[0])))[0]
            p2 = list(zip(*np.where(grid == fgs[1])))[0]
            out = grid.copy()
            r, c = p1
            while r != p2[0]:
                r += 1 if p2[0] > r else -1
                if out[r, c] == bg: out[r, c] = bc
            while c != p2[1]:
                c += 1 if p2[1] > c else -1
                if out[r, c] == bg: out[r, c] = bc
            return out

        if self._avg_score(draw, pairs) > 0.9: return draw(test_input)
        return None

    def _try_xor_halves_remap(self, pairs, test_input):
        """XORs top/bottom or left/right halves and applies learned color."""
        for x, y in pairs:
            h, w = x.shape
            if h % 2 != 0: continue
            half = h // 2
            top, bot = x[:half, :], x[half:, :]
            xor_mask = (top != 0) ^ (bot != 0)
            target_colors = [c for c in np.unique(y) if c != 0]
            if not target_colors: continue
            tc = target_colors[0]
            
            def apply_xor(grid):
                th, tw = grid.shape
                if th % 2 != 0: return grid
                tm = th // 2
                t, b = grid[:tm, :], grid[tm:, :]
                out = np.zeros((tm, tw), dtype=grid.dtype)
                out[(t != 0) ^ (b != 0)] = tc
                return out

            if self._avg_score(apply_xor, pairs) > 0.9:
                return apply_xor(test_input)
        return None

    def _try_room_pair_reflection(self, pairs, test_input):
        """Reflects patterns across dividers (usually color 8)."""
        def find_dividers(grid):
            rows, cols = grid.shape
            div_r = [r for r in range(rows) if all(grid[r, :] == 8)]
            div_c = [c for c in range(cols) if all(grid[:, c] == 8)]
            return div_r, div_c

        def reflect(grid):
            dr, dc = find_dividers(grid)
            if not dr and not dc: return grid
            # (Simplification of your reflection logic)
            out = grid.copy()
            if dr:
                mid = dr[0]
                top = grid[:mid, :]
                out[mid+1:mid+1+top.shape[0], :] = np.flipud(top)
            return out

        if self._avg_score(reflect, pairs) > 0.9: return reflect(test_input)
        return None

    # =========================================================================
    # CORE ENGINE
    # =========================================================================

    def make_predictions(self, arc_problem: ArcProblem) -> list:
        pairs = []
        for s in arc_problem.training_set():
            pairs.append((s.get_input_data().data(), s.get_output_data().data()))
        test_input = arc_problem.test_set().get_input_data().data()

        candidates = []
        def add(score, name, result):
            if result is not None and isinstance(result, np.ndarray):
                candidates.append((score, name, result))

        # --- 1. Specialized Solvers (Prioritized) ---
        add(1.0, "bridge", self._try_bridge_path(pairs, test_input))
        add(1.0, "xor", self._try_xor_halves_remap(pairs, test_input))
        add(0.98, "rooms", self._try_room_pair_reflection(pairs, test_input))
        
        # --- 2. Geometric Primitives ---
        primitives = [
            ("id", lambda g: g),
            ("rot90", lambda g: np.rot90(g, 1)),
            ("rot180", lambda g: np.rot90(g, 2)),
            ("flipud", np.flipud),
            ("fliplr", np.fliplr),
            ("crop", self._crop)
        ]
        for name, fn in primitives:
            score = self._avg_score(fn, pairs)
            if score > 0: add(score, name, fn(test_input))

        # --- 3. Color & Object Transforms ---
        add(0.95, "color_map", self._try_color_mapping(pairs, test_input))

        # --- Sorting and Selection ---
        candidates.sort(reverse=True, key=lambda t: t[0])
        
        # Deduplicate results
        seen = set()
        final_preds = []
        for score, name, pred in candidates:
            key = (pred.shape, pred.tobytes())
            if key not in seen:
                seen.add(key)
                final_preds.append(pred)
            if len(final_preds) >= 3: break
            
        if not final_preds:
            final_preds = [test_input.copy()]
            
        return final_preds