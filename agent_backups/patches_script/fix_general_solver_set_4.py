from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_empty_to_layered_maze_v3(self, pairs, test_input):
        """
        General empty square grid -> layered inward maze.
        Validates exactly on training before firing.
        """
        def maze(h, w, color):
            if h != w:
                return np.zeros((h, w), dtype=int)

            out = np.zeros((h, w), dtype=int)

            top, bottom = 0, h - 1
            left, right = 0, w - 1

            while top <= bottom and left <= right:
                start = max(0, left - 2)

                # top horizontal wall
                out[top, start:right + 1] = color

                # right vertical wall
                out[top:bottom + 1, right] = color

                # bottom horizontal wall
                out[bottom, left:right + 1] = color

                # left vertical wall, delayed by 2 rows to create openings
                if top + 2 <= bottom:
                    out[top + 2:bottom + 1, left] = color

                top += 2
                bottom -= 2
                left += 2
                right -= 2

            return out

        learned_color = None

        for x, y in pairs:
            if np.any(x != 0):
                return None

            fg = [int(c) for c in np.unique(y) if int(c) != 0]
            if not fg or len(set(fg)) != 1:
                return None

            color = fg[0]
            if learned_color is None:
                learned_color = color
            elif learned_color != color:
                return None

            if not np.array_equal(maze(y.shape[0], y.shape[1], color), y):
                return None

        return maze(test_input.shape[0], test_input.shape[1], learned_color)
'''

if "_try_empty_to_layered_maze_v3" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(6.0, "empty_to_layered_maze_v3", self._try_empty_to_layered_maze_v3(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 4 applied.")