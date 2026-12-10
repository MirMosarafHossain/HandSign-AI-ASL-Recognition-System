
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import math

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPORT_DIR = Path("reports")

CSV_PATH = REPORT_DIR / "misclassified_images_verified.csv"

OUTPUT_DIR = REPORT_DIR / "misclassified_images_verified"

GRAPH_DIR = REPORT_DIR / "error_visualizations"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# Number of images per graph
IMAGES_PER_PAGE = 12

# --------------------------------------------------
# CHECK FILES
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError("Verified misclassified CSV not found!")

df = pd.read_csv(CSV_PATH)

if df.empty:
    print("No misclassified images found!")
    raise SystemExit

# Check required columns
required_columns = [
    "Image Name",
    "Actual Letter",
    "Predicted Letter",
    "Confidence (%)",
    "Review Copy Path"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing CSV column: {column}")

print("\nMISCLASSIFIED IMAGE VISUALIZATION")
print("----------------------------------")
print("Total images:", len(df))

# --------------------------------------------------
# SORT IMAGES
# --------------------------------------------------

df = df.sort_values(
    by=["Actual Letter", "Predicted Letter", "Image Name"]
).reset_index(drop=True)

# --------------------------------------------------
# GENERATE VISUALIZATION PAGES
# --------------------------------------------------

total_images = len(df)

total_pages = math.ceil(total_images / IMAGES_PER_PAGE)

for page in range(total_pages):

    start = page * IMAGES_PER_PAGE
    end = min(start + IMAGES_PER_PAGE, total_images)

    page_df = df.iloc[start:end]

    fig, axes = plt.subplots(
        3, 4,
        figsize=(16, 12)
    )

    axes = axes.flatten()

    for index, (_, row) in enumerate(page_df.iterrows()):

        image_path = Path(row["Review Copy Path"])

        ax = axes[index]

        if image_path.exists():

            image = Image.open(image_path).convert("RGB")

            ax.imshow(image)

            ax.set_title(
                f"Actual: {row['Actual Letter']}\n"
                f"Predicted: {row['Predicted Letter']}\n"
                f"Confidence: {row['Confidence (%)']:.2f}%",
                fontsize=10
            )

        else:
            ax.text(
                0.5, 0.5,
                "Image not found",
                ha="center",
                va="center"
            )

        ax.axis("off")

    # Hide unused axes
    for index in range(len(page_df), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        "HandSign AI – ASL Recognition System\n"
        f"Misclassified Images - Page {page + 1}/{total_pages}",
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = GRAPH_DIR / f"misclassified_page_{page + 1}.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)

# --------------------------------------------------
# CLASS-WISE ERROR PAIR SUMMARY
# --------------------------------------------------

summary = (
    df.groupby(
        ["Actual Letter", "Predicted Letter"]
    )
    .size()
    .reset_index(name="Error Count")
    .sort_values(
        by="Error Count",
        ascending=False
    )
)

summary_path = GRAPH_DIR / "misclassification_pair_summary.csv"

summary.to_csv(summary_path, index=False)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\nVISUALIZATION COMPLETED SUCCESSFULLY!")
print("--------------------------------------")
print("Total misclassified images:", total_images)
print("Total visualization pages:", total_pages)
print("Images per page:", IMAGES_PER_PAGE)
print("Visualization folder:", GRAPH_DIR)
print("Pair summary:", summary_path)

print("\nTOP 10 ERROR PAIRS")
print(summary.head(10).to_string(index=False))
