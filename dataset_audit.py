
import cv2
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageFilter
from collections import defaultdict

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "asl_image_dataset"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

CLASSES_TO_AUDIT = ["B", "D"]

results = []
hash_groups = defaultdict(list)

print("=" * 55)
print("HandSign AI - ASL Dataset Audit")
print("=" * 55)

for class_name in CLASSES_TO_AUDIT:
    class_dir = DATA_DIR / class_name

    if not class_dir.exists():
        print(f"Folder not found: {class_dir}")
        continue

    print(f"\nAuditing class: {class_name}")

    image_files = sorted([
        p for p in class_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    for image_path in image_files:
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                width, height = image.size

                # Exact duplicate hash
                image_hash = hashlib.sha256(
                    image.tobytes()
                ).hexdigest()

                hash_groups[image_hash].append(
                    f"{class_name}/{image_path.name}"
                )

                # Image quality analysis
                gray = cv2.cvtColor(
                    np.array(image), cv2.COLOR_RGB2GRAY
                )

                brightness = float(np.mean(gray))
                blur_score = float(
                    cv2.Laplacian(gray, cv2.CV_64F).var()
                )

                results.append({
                    "Class": class_name,
                    "Filename": image_path.name,
                    "Width": width,
                    "Height": height,
                    "Brightness": round(brightness, 2),
                    "Blur_Score": round(blur_score, 2),
                    "Exact_Hash": image_hash
                })

        except Exception as error:
            print(f"Could not read {image_path.name}: {error}")

    print(f"Images scanned: {len(image_files)}")

# Save image audit report
df = pd.DataFrame(results)

csv_path = REPORT_DIR / "dataset_audit_report.csv"
df.to_csv(csv_path, index=False)

# Find exact duplicates
duplicate_rows = []

for image_hash, files in hash_groups.items():
    if len(files) > 1:
        duplicate_rows.append({
            "Hash": image_hash,
            "Files": " | ".join(files),
            "Count": len(files)
        })

duplicate_df = pd.DataFrame(duplicate_rows)
duplicate_path = REPORT_DIR / "exact_duplicates.csv"
duplicate_df.to_csv(duplicate_path, index=False)

# Summary
print("\n" + "=" * 55)
print("AUDIT COMPLETED")
print("=" * 55)

print(f"Total images scanned: {len(df)}")
print(f"Exact duplicate groups: {len(duplicate_df)}")

if not df.empty:
    print("\nClass-wise image counts:")
    print(df.groupby("Class").size())

    print("\nQuality review candidates:")
    print("Dark images: Brightness below 50")
    print("Potentially blurry images: Blur score below 50")

    print("\nDark images:")
    print(df[df["Brightness"] < 50][["Class", "Filename", "Brightness"]])

    print("\nPotentially blurry images:")
    print(df[df["Blur_Score"] < 50][["Class", "Filename", "Blur_Score"]])

print(f"\nReports saved inside: {REPORT_DIR}")
print(f"Main report: {csv_path}")
print(f"Duplicate report: {duplicate_path}")

print("\nNo dataset images were deleted or modified.")
