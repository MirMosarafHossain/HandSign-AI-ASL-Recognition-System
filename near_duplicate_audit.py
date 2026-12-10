
from pathlib import Path
from PIL import Image
import imagehash
import pandas as pd
from itertools import combinations

# Dataset location
DATA_DIR = Path("data/asl_image_dataset")

# Only audit B and D classes
CLASSES = ["B", "D"]

# Reports folder
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# Near-duplicate threshold
# Lower distance means more visually similar images
THRESHOLD = 8

print("\nHandSign AI - Near Duplicate Detection\n")

image_records = []

# Generate perceptual hashes
for class_name in CLASSES:
    class_dir = DATA_DIR / class_name

    if not class_dir.exists():
        print(f"Class folder not found: {class_name}")
        continue

    print(f"Processing class: {class_name}")

    for image_path in sorted(class_dir.iterdir()):
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                image_hash = imagehash.phash(img)

            image_records.append({
                "class": class_name,
                "filename": image_path.name,
                "path": str(image_path),
                "hash": image_hash
            })

        except Exception as error:
            print(f"Could not process {image_path.name}: {error}")

print(f"\nTotal images processed: {len(image_records)}")

# Compare image pairs
results = []

for image1, image2 in combinations(image_records, 2):
    distance = image1["hash"] - image2["hash"]

    if distance <= THRESHOLD:
        results.append({
            "class_1": image1["class"],
            "image_1": image1["filename"],
            "class_2": image2["class"],
            "image_2": image2["filename"],
            "hash_distance": distance,
            "image_1_path": image1["path"],
            "image_2_path": image2["path"]
        })

# Save report
report_path = REPORT_DIR / "near_duplicate_report.csv"

columns = [
    "class_1", "image_1", "class_2", "image_2",
    "hash_distance", "image_1_path", "image_2_path"
]

df = pd.DataFrame(results, columns=columns)
df.to_csv(report_path, index=False)

print("\nNEAR DUPLICATE AUDIT COMPLETED")
print(f"Threshold: {THRESHOLD}")
print(f"Potential similar image pairs: {len(results)}")
print(f"Report saved: {report_path}")

if len(results) == 0:
    print("\nNo potential near-duplicate pairs found.")

print("\nNo dataset images were deleted or modified.")
