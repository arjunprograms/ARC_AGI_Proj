from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_empty_tile_neighbor_flip_completion(self, pairs, test_input):
        """
        Partitioned grid rule:
        Empty tiles are completed by flipping a neighboring nonempty tile:
        - left/right neighbor -> horizontal flip
        - above/below neighbor -> vertical flip
        Validates exactly on training pairs.
        """
        def find_dividers(g):
            H, W = g.shape
            row_divs = [r for r in range(H) if len(set(g[r])) == 1 and int(g[r,0]) != 0]
            col_divs = [c for c in range(W) if len(set(g[:,c])) == 1 and int(g[0,c]) != 0]
            return row_divs, col_divs

        def ranges(ds, n):
            ds = [-1] + ds + [n]
            return [(ds[i]+1, ds[i+1]) for i in range(len(ds)-1) if ds[i]+1 < ds[i+1]]

        def fn(g):
            out = g.copy()
            row_divs, col_divs = find_dividers(g)
            rr = ranges(row_divs, g.shape[0])
            cr = ranges(col_divs, g.shape[1])

            tiles = {}
            for i, (r0, r1) in enumerate(rr):
                for j, (c0, c1) in enumerate(cr):
                    tiles[(i,j)] = g[r0:r1, c0:c1].copy()

            for i, (r0, r1) in enumerate(rr):
                for j, (c0, c1) in enumerate(cr):
                    tile = tiles[(i,j)]
                    if np.any(tile != 0):
                        continue

                    candidates = []

                    if (i, j-1) in tiles and np.any(tiles[(i,j-1)] != 0):
                        candidates.append(np.fliplr(tiles[(i,j-1)]))
                    if (i, j+1) in tiles and np.any(tiles[(i,j+1)] != 0):
                        candidates.append(np.fliplr(tiles[(i,j+1)]))
                    if (i-1, j) in tiles and np.any(tiles[(i-1,j)] != 0):
                        candidates.append(np.flipud(tiles[(i-1,j)]))
                    if (i+1, j) in tiles and np.any(tiles[(i+1,j)] != 0):
                        candidates.append(np.flipud(tiles[(i+1,j)]))

                    unique = []
                    for cand in candidates:
                        if cand.shape == tile.shape and not any(np.array_equal(cand, u) for u in unique):
                            unique.append(cand)

                    if len(unique) == 1:
                        out[r0:r1, c0:c1] = unique[0]

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_empty_tile_neighbor_flip_completion" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(9.5, "empty_tile_neighbor_flip_completion", self._try_empty_tile_neighbor_flip_completion(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 17 applied.")