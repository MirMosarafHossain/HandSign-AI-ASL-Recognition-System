
from pathlib import Path
import shutil
import zipfile

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Original visualization folder
SOURCE_DIR = BASE_DIR / "reports" / "error_visualizations"

# CSV is inside error_visualizations
CSV_FILE = SOURCE_DIR / "misclassification_pair_summary.csv"

# Output locations
OUTPUT_DIR = BASE_DIR / "reports" / "complete_error_review"
ZIP_FILE = BASE_DIR / "reports" / "Complete_Error_Review.zip"

# Verify source folder and CSV
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Folder not found: {SOURCE_DIR}")

if not CSV_FILE.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_FILE}")

# Find all visualization pages
image_files = sorted(
    SOURCE_DIR.glob("misclassified_page_*.png"),
    key=lambda p: int(p.stem.split("_")[-1])
)

if len(image_files) != 13:
    raise ValueError(
        f"Expected 13 image pages, but found {len(image_files)}"
    )

# Create output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Remove only old copied review files
for old_file in OUTPUT_DIR.iterdir():
    if old_file.is_file():
        old_file.unlink()

# Copy 13 images
for image_file in image_files:
    shutil.copy2(image_file, OUTPUT_DIR / image_file.name)

# Copy CSV
shutil.copy2(CSV_FILE, OUTPUT_DIR / CSV_FILE.name)

# Create ZIP
if ZIP_FILE.exists():
    ZIP_FILE.unlink()

with zipfile.ZipFile(
    ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED
) as zipf:
    for file in sorted(OUTPUT_DIR.iterdir()):
        if file.is_file():
            zipf.write(
                file,
                arcname=f"complete_error_review/{file.name}"
            )

# Verify ZIP contents
with zipfile.ZipFile(ZIP_FILE, "r") as zipf:
    contents = zipf.namelist()

print("\n====================================")
print("ERROR REVIEW ZIP CREATED SUCCESSFULLY")
print("====================================")
print(f"Images copied: {len(image_files)}")
print("CSV copied: 1")
print(f"Total files: {len(contents)}")
print(f"\nZIP file: {ZIP_FILE}")
print("\nZIP contents:")
for name in contents:
    print(name)

print("\nOriginal files remain unchanged.")
