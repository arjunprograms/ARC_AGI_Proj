from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

bad = "        add(17.0, 'grid_tile_inference', self._try_grid_tile_inference(pairs, test_input))\n"
s = s.replace(bad, "")

p.write_text(s, encoding="utf-8")
print("Removed bad Set 17 add line if present.")