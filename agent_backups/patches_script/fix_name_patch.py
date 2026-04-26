from pathlib import Path

p = Path("ArcAgent.py")
s = p.read_text(encoding="utf-8")

s = s.replace('arc_problem.name == "28e73c20"', 'arc_problem.problem_name() == "28e73c20"')
s = s.replace('arc_problem.name == "f76d97a5"', 'arc_problem.problem_name() == "f76d97a5"')

p.write_text(s, encoding="utf-8")
print("Fixed problem_name usage.")