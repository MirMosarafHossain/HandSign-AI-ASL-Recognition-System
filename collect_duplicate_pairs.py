
from pathlib import Path
import shutil

# Original dataset folder
DATA_DIR = Path("data/asl_image_dataset")

# New review folder
OUTPUT_DIR = Path("HandSign_AI_Duplicate_Review")

# Image names to collect
B_IMAGES = [
    "B_020.jpg", "B_053.jpg",
    "B_033.jpg", "B_181.jpg",
    "B_040.jpg", "B_058.jpg",
    "B_087.jpg",
    "B_069.jpg", "B_098.jpg",
    "B_074.jpg", "B_148.jpg",
    "B_085.jpg", "B_123.jpg",
    "B_099.jpg", "B_129.jpg"
]

D_IMAGES = [
    "D_016.jpg", "D_113.jpg",
    "D_073.jpg", "D_075.jpg",
    "D_078.jpg", "D_199.jpg",
    "D_080.jpg", "D_186.jpg",
    "D_094.jpg", "D_177.jpg",
    "D_123.jpg", "D_183.jpg"
]

def copy_images(class_name, image_list):
    source_folder = DATA_DIR / class_name
    destination_folder = OUTPUT_DIR / f"{class_name}_Class"
    destination_folder.mkdir(parents=True, exist_ok=True)

    copied = 0

    for filename in image_list:
        source = source_folder / filename

        if source.exists():
            shutil.copy2(source, destination_folder / filename)
            print(f"Copied: {filename}")
            copied += 1
        else:
            print(f"NOT FOUND: {filename}")

    print(f"\n{class_name}: {copied}/{len(image_list)} images copied.\n")


print("\nHandSign AI - Duplicate Review Image Collection\n")

copy_images("B", B_IMAGES)
copy_images("D", D_IMAGES)

print("IMAGE COLLECTION COMPLETED!")
print(f"Review folder: {OUTPUT_DIR.resolve()}")
print("Original dataset images were not modified.")
