import json, os

name = "25d487eb.json"
path = os.path.join("Milestones", "C", name)

with open(path) as f:
    data = json.load(f)

for i, ex in enumerate(data["train"]):
    print(f"\nTRAIN {i}")
    print("INPUT:")
    for row in ex["input"]:
        print(row)
    print("OUTPUT:")
    for row in ex["output"]:
        print(row)

print("\nTEST INPUT:")
for row in data["test"][0]["input"]:
    print(row)

print("\nTEST OUTPUT:")
for row in data["test"][0]["output"]:
    print(row)