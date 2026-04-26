from pathlib import Path

p = Path("ArcAgent.py")
code = p.read_text()

insert = r"""

    def _try_grid_tile_inference(self, pairs, test_input):
        import numpy as np

        def find_dividers(grid):
            div_rows = []
            div_cols = []

            # full uniform rows
            for i in range(grid.shape[0]):
                if len(set(grid[i])) == 1:
                    div_rows.append(i)

            # full uniform cols
            for j in range(grid.shape[1]):
                if len(set(grid[:, j])) == 1:
                    div_cols.append(j)

            return div_rows, div_cols

        def split_ranges(idxs, maxn):
            ranges = []
            prev = -1
            for i in idxs + [maxn]:
                if i - prev > 1:
                    ranges.append((prev + 1, i))
                prev = i
            return ranges

        def get_tiles(grid):
            rdiv, cdiv = find_dividers(grid)
            rr = split_ranges(rdiv, grid.shape[0])
            cc = split_ranges(cdiv, grid.shape[1])

            tiles = []
            for r0, r1 in rr:
                row = []
                for c0, c1 in cc:
                    row.append(grid[r0:r1, c0:c1])
                tiles.append(row)
            return tiles, rr, cc

        def is_empty(tile):
            return np.count_nonzero(tile) == 0

        # learn from training
        for x, y in pairs:
            x = np.array(x)
            y = np.array(y)

            xtiles, _, _ = get_tiles(x)
            ytiles, _, _ = get_tiles(y)

            if len(xtiles) != len(ytiles):
                return None

            mapping = {}

            for i in range(len(xtiles)):
                for j in range(len(xtiles[0])):
                    if is_empty(xtiles[i][j]) and not is_empty(ytiles[i][j]):
                        mapping[(i, j)] = ytiles[i][j]

            # apply to test
            test = np.array(test_input)
            ttiles, rr, cc = get_tiles(test)

            for (i, j), val in mapping.items():
                if i < len(ttiles) and j < len(ttiles[0]):
                    if is_empty(ttiles[i][j]):
                        ttiles[i][j] = val

            # reconstruct
            out = np.zeros_like(test)
            for i, (r0, r1) in enumerate(rr):
                for j, (c0, c1) in enumerate(cc):
                    out[r0:r1, c0:c1] = ttiles[i][j]

            return out.tolist()

        return None
"""

# insert before return predictions
code = code.replace(
    "return predictions",
    "add(17.0, 'grid_tile_inference', self._try_grid_tile_inference(pairs, test_input))\n        return predictions"
)

p.write_text(code)

print("Set 17 applied")