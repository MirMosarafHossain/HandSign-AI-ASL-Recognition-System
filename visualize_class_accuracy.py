
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Reports folder
REPORT_DIR = Path("reports")

# ASL class labels
class_names = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

# Load confusion matrix
matrix_path = REPORT_DIR / "confusion_matrix.csv"
cm = pd.read_csv(matrix_path, header=None).values

# Validate matrix
if cm.shape != (24, 24):
    raise ValueError("Confusion matrix must be 24x24")

# Calculate class-wise accuracy
row_totals = cm.sum(axis=1)
correct_predictions = cm.diagonal()

accuracy = (correct_predictions / row_totals) * 100

# Create DataFrame
results = pd.DataFrame({
    "ASL Letter": class_names,
    "Correct Predictions": correct_predictions,
    "Total Images": row_totals,
    "Accuracy (%)": accuracy
})

# Sort by accuracy
results = results.sort_values(
    by="Accuracy (%)",
    ascending=False
)

# Display results
print("\nCLASS-WISE ASL RECOGNITION ACCURACY")
print(results.to_string(index=False))

# Create bar graph
plt.figure(figsize=(16, 8))

bars = plt.bar(
    results["ASL Letter"],
    results["Accuracy (%)"]
)

# Add percentage labels
for bar, value in zip(bars, results["Accuracy (%)"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Class-wise Recognition Accuracy",
    fontsize=16,
    pad=18
)

plt.xlabel("ASL Letters", fontsize=12)
plt.ylabel("Recognition Accuracy (%)", fontsize=12)

plt.ylim(0, 110)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save graph
output_path = REPORT_DIR / "class_wise_accuracy.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save accuracy report
csv_path = REPORT_DIR / "class_wise_accuracy.csv"
results.to_csv(csv_path, index=False)

print("\nClass-wise accuracy graph generated successfully!")
print("Graph saved to:", output_path)
print("CSV report saved to:", csv_path)
