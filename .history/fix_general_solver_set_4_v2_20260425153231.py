from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

old = '''                if top + 2 <= bottom:
                    out[top + 2:bottom + 1, left] = color'''

new = '''                if top + 2 <= bottom:
                    out[top + 2:bottom + 1, left] = color

                # even-sized grids need the small center bridge
                if h % 4 == 0 and h == w and h >= 8:
                    mid = h // 2
                    if 0 <= mid < h and 0 <= mid - 1 < w:
                        out[mid, mid - 1] = color'''

if old not in s:
    print("Target block not found.")
else:
    s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("Set 4 v2 applied.")