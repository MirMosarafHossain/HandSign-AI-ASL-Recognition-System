
from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset directory
DATASET_DIR = BASE_DIR / "data" / "asl_image_dataset"

# Report directory
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# ASL classes (24 classes, excluding J and Z)
CLASSES = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

# Supported image extensions
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

def count_images(folder):
    if not folder.exists():
        return 0

    return sum(
        1 for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

def main():

    print("\n===================================")
    print("HANDSIGN AI - DATASET AUDIT")
    print("===================================\n")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    records = []

    for class_name in CLASSES:

        class_folder = DATASET_DIR / class_name

        image_count = count_images(class_folder)

        records.append({
            "Class": class_name,
            "Image_Count": image_count,
            "Folder_Exists": class_folder.exists()
        })

        print(
            f"Class {class_name}: "
            f"{image_count} images"
        )

    df = pd.DataFrame(records)

    total_images = df["Image_Count"].sum()
    missing_classes = df.loc[
        df["Image_Count"] == 0, "Class"
    ].tolist()

    # Save CSV report
    csv_path = REPORT_DIR / "complete_dataset_audit.csv"
    df.to_csv(csv_path, index=False)

    # Save text report
    txt_path = REPORT_DIR / "complete_dataset_audit.txt"

    with open(txt_path, "w", encoding="utf-8") as report:

        report.write("HANDSIGN AI - COMPLETE DATASET AUDIT\n")
        report.write("=" * 45 + "\n\n")

        report.write(f"Dataset path: {DATASET_DIR}\n")
        report.write(f"Total classes: {len(CLASSES)}\n")
        report.write(f"Total images: {total_images}\n\n")

        report.write("CLASS-WISE IMAGE COUNT\n")
        report.write("-" * 45 + "\n")

        for _, row in df.iterrows():
            report.write(
                f"{row['Class']}: {row['Image_Count']} images\n"
            )

        report.write("\nMISSING OR EMPTY CLASSES\n")
        report.write("-" * 45 + "\n")

        if missing_classes:
            report.write(", ".join(missing_classes))
        else:
            report.write("None")

    print("\n===================================")
    print("DATASET AUDIT COMPLETED")
    print("===================================")

    print(f"Total classes: {len(CLASSES)}")
    print(f"Total images: {total_images}")

    if missing_classes:
        print("Empty or missing classes:", missing_classes)
    else:
        print("All 24 class folders contain images.")

    print(f"\nCSV report: {csv_path}")
    print(f"Text report: {txt_path}")

    print("\nOriginal dataset remains unchanged.")

if __name__ == "__main__":
    main()

