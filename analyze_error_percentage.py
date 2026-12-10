
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Create reports directory
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# ASL classes
class_names = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

# Load confusion matrix
cm = pd.read_csv(
    REPORT_DIR / "confusion_matrix.csv",
    header=None
).values

# Validate matrix
if cm.shape != (24, 24):
    raise ValueError("Confusion matrix must be 24x24.")

# Calculate class-wise statistics
results = []

for i, letter in enumerate(class_names):

    total_images = int(cm[i].sum())
    correct_predictions = int(cm[i, i])
    incorrect_predictions = total_images - correct_predictions

    error_percentage = (
        incorrect_predictions / total_images * 100
        if total_images > 0 else 0
    )

    accuracy_percentage = (
        correct_predictions / total_images * 100
        if total_images > 0 else 0
    )

    results.append({
        "ASL Letter": letter,
        "Total Images": total_images,
        "Correct Predictions": correct_predictions,
        "Incorrect Predictions": incorrect_predictions,
        "Accuracy (%)": round(accuracy_percentage, 2),
        "Error Percentage (%)": round(error_percentage, 2)
    })

# Create DataFrame
df = pd.DataFrame(results)

# Sort by error percentage
df = df.sort_values(
    by="Error Percentage (%)",
    ascending=False
).reset_index(drop=True)

# Display results
print("\nCLASS-WISE ERROR PERCENTAGE ANALYSIS")
print(df.to_string(index=False))

# Overall statistics
total_images = int(cm.sum())
total_correct = int(np.trace(cm))
total_errors = total_images - total_correct

overall_error = total_errors / total_images * 100
overall_accuracy = total_correct / total_images * 100

print("\nOVERALL ERROR ANALYSIS")
print("Total Validation Images:", total_images)
print("Correct Predictions:", total_correct)
print("Incorrect Predictions:", total_errors)
print(f"Overall Accuracy: {overall_accuracy:.2f}%")
print(f"Overall Error Percentage: {overall_error:.2f}%")

# Save CSV report
csv_path = REPORT_DIR / "class_wise_error_percentage.csv"
df.to_csv(csv_path, index=False)

# Plot class-wise error percentage
plt.figure(figsize=(13, 8))

plt.barh(
    df["ASL Letter"],
    df["Error Percentage (%)"]
)

plt.gca().invert_yaxis()

plt.axvline(
    overall_error,
    linestyle="--",
    label=f"Overall Error: {overall_error:.2f}%"
)

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Class-Wise Misclassification Percentage",
    fontsize=15,
    pad=18
)

plt.xlabel("Error Percentage (%)")
plt.ylabel("ASL Alphabet Letter")

plt.legend()
plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()

# Save graph
graph_path = REPORT_DIR / "class_wise_error_percentage.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nError percentage analysis completed successfully!")
print("CSV Report:", csv_path)
print("Graph:", graph_path)

# Identify five weakest classes
print("\nTOP 5 CLASSES NEEDING IMPROVEMENT")

for _, row in df.head(5).iterrows():
    print(
        f"{row['ASL Letter']}: "
        f"{row['Error Percentage (%)']:.2f}% error"
    )
