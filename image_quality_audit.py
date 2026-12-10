
from pathlib import Path
from PIL import Image
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data" / "asl_image_dataset"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

records = []

print("\nHANDSIGN AI - IMAGE QUALITY AUDIT")
print("=" * 45)

for class_folder in sorted(DATASET_DIR.iterdir()):
    if not class_folder.is_dir():
        continue

    for image_path in class_folder.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode

            status = "OK"
            error = ""

        except Exception as e:
            width = None
            height = None
            mode = None
            status = "CORRUPTED"
            error = str(e)

        records.append({
            "Class": class_folder.name,
            "Image": image_path.name,
            "Width": width,
            "Height": height,
            "Mode": mode,
            "Status": status,
            "Error": error
        })

        if status == "CORRUPTED":
            print("CORRUPTED:", image_path)

df = pd.DataFrame(records)

csv_path = REPORT_DIR / "image_quality_audit.csv"
df.to_csv(csv_path, index=False)

total = len(df)
corrupted = (df["Status"] == "CORRUPTED").sum()
valid = total - corrupted

print("\n" + "=" * 45)
print("IMAGE QUALITY AUDIT COMPLETED")
print("=" * 45)
print("Total images scanned:", total)
print("Valid images:", valid)
print("Corrupted images:", corrupted)
print("CSV Report:", csv_path)
print("\nOriginal dataset remains unchanged.")
