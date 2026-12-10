
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Reports directory
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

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
    raise ValueError("Expected a 24x24 confusion matrix.")

if cm.sum() != 960:
    raise ValueError("Expected 960 validation predictions.")

# Collect incorrect predictions
errors = []

for actual_index in range(len(class_names)):
    for predicted_index in range(len(class_names)):

        if actual_index != predicted_index:
            count = int(cm[actual_index, predicted_index])

            if count > 0:
                errors.append({
                    "Actual Letter": class_names[actual_index],
                    "Predicted Letter": class_names[predicted_index],
                    "Misclassification Count": count
                })

# Create error DataFrame
error_df = pd.DataFrame(errors)

# Sort by error count
error_df = error_df.sort_values(
    by="Misclassification Count",
    ascending=False
).reset_index(drop=True)

# Display top 15 errors
print("\nTOP 15 ASL MODEL MISCLASSIFICATIONS")
print(error_df.head(15).to_string(index=False))

# Calculate total errors
total_errors = int(error_df["Misclassification Count"].sum())

print("\nERROR ANALYSIS SUMMARY")
print("Total Validation Images:", int(cm.sum()))
print("Correct Predictions:", int(np.trace(cm)))
print("Incorrect Predictions:", total_errors)

# Save complete error report
csv_path = REPORT_DIR / "model_error_analysis.csv"
error_df.to_csv(csv_path, index=False)

# Create top 15 error graph
top_errors = error_df.head(15).copy()

top_errors["Error Pair"] = (
    top_errors["Actual Letter"]
    + " → "
    + top_errors["Predicted Letter"]
)

plt.figure(figsize=(13, 8))

plt.barh(
    top_errors["Error Pair"],
    top_errors["Misclassification Count"]
)

plt.gca().invert_yaxis()

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Top 15 Model Misclassifications",
    fontsize=15,
    pad=18
)

plt.xlabel("Number of Incorrect Predictions")
plt.ylabel("Actual Letter → Predicted Letter")

plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save graph
graph_path = REPORT_DIR / "model_error_analysis.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nError analysis completed successfully!")
print("Complete error report saved to:", csv_path)
print("Error graph saved to:", graph_path)
