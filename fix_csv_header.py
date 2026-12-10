import csv
from pathlib import Path
import os

file_path = Path("data/landmarks.csv")
temp_path = Path("data/landmarks_fixed.csv")

header = ["label"] + [f"f{i}" for i in range(63)]

with file_path.open("r", newline="") as f:
    rows = list(csv.reader(f))

if not rows:
    print("ERROR: CSV file is empty.")

elif rows[0][0].strip().lower() == "label":
    print("Header already exists. No changes needed.")

else:
    bad_rows = [
        i + 1 for i, row in enumerate(rows)
        if len(row) != 64
    ]

    if bad_rows:
        print("ERROR: Invalid rows:", bad_rows[:10])
        print("Original file was not changed.")

    else:
        with temp_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        os.replace(temp_path, file_path)
        print("SUCCESS: CSV header added!")
        print("Total samples:", len(rows))