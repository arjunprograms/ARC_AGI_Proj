import json, os

name = "dc433765.json"
path = os.path.join("Milestones", "C", name)

with open(path) as f:
    data = json.load(f)

print("=== TRAINING EXAMPLES ===")

for i, ex in enumerate(data["train"]):
    print(f"\nTRAIN {i}")
    print("INPUT:")
    for row in ex["input"]:
        print(row)
    print("OUTPUT:")
    for row in ex["output"]:
        print(row)

print("\n=== TEST INPUT ===")
for row in data["test"][0]["input"]:
    print(row)

print("\n=== TEST OUTPUT ===")
for row in data["test"][0]["output"]:
    print(row)