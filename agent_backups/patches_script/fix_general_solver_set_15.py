from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

insert = r'''
    def _try_complete_2_symmetry_inside_8_frames(self, pairs, test_input):
        """
        For each connected 8-frame/object:
        - find its bounding box
        - find 2-cells inside it
        - complete the 2-pattern by reflecting across the bbox horizontal/vertical axes
        """
        def comps_of_8(g):
            seen = set()
            comps = []
            H, W = g.shape

            for r in range(H):
                for c in range(W):
                    if g[r, c] != 8 or (r, c) in seen:
                        continue

                    stack = [(r, c)]
                    comp = []

                    while stack:
                        rr, cc = stack.pop()
                        if (rr, cc) in seen:
                            continue
                        if not (0 <= rr < H and 0 <= cc < W):
                            continue
                        if g[rr, cc] != 8:
                            continue

                        seen.add((rr, cc))
                        comp.append((rr, cc))

                        for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
                            stack.append((rr+dr, cc+dc))

                    comps.append(comp)

            return comps

        def fn(g):
            out = g.copy()

            for comp in comps_of_8(g):
                rs = [r for r, c in comp]
                cs = [c for r, c in comp]

                r0, r1 = min(rs), max(rs)
                c0, c1 = min(cs), max(cs)

                twos = []
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        if g[r, c] == 2:
                            twos.append((r, c))

                if not twos:
                    continue

                for r, c in list(twos):
                    reflected = [
                        (r, c),
                        (r0 + r1 - r, c),
                        (r, c0 + c1 - c),
                        (r0 + r1 - r, c0 + c1 - c),
                    ]

                    for rr, cc in reflected:
                        if 0 <= rr < g.shape[0] and 0 <= cc < g.shape[1]:
                            if out[rr, cc] == 0 or out[rr, cc] == 2:
                                out[rr, cc] = 2

            return out

        for x, y in pairs:
            if not np.array_equal(fn(x), y):
                return None

        return fn(test_input)
'''

if "_try_complete_2_symmetry_inside_8_frames" not in s:
    s = s.replace(
        "    def make_predictions(self, arc_problem: ArcProblem) -> list:",
        insert + "\n    def make_predictions(self, arc_problem: ArcProblem) -> list:"
    )

line = '        add(9.2, "complete_2_symmetry_inside_8_frames", self._try_complete_2_symmetry_inside_8_frames(pairs, test_input))\n'

if line.strip() not in s:
    s = s.replace("        # --- Sort and deduplicate ---", line + "        # --- Sort and deduplicate ---")

p.write_text(s, encoding="utf-8")
print("General solver set 15 applied.")