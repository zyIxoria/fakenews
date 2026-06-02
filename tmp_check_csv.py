import csv

for path in ["data/Fake.csv", "data/True.csv"]:
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader)
        print(path, header)
