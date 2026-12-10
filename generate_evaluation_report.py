
import pandas as pd
from pathlib import Path
from datetime import datetime

# Project report directory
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
    raise ValueError("Confusion matrix must be 24x24")

total_images = int(cm.sum())
correct = int(cm.diagonal().sum())
incorrect = total_images - correct

overall_accuracy = (correct / total_images) * 100

# Class-wise accuracy
row_totals = cm.sum(axis=1)
diagonal = cm.diagonal()

class_accuracy = (diagonal / row_totals) * 100

class_results = pd.DataFrame({
    "ASL Letter": class_names,
    "Correct Predictions": diagonal,
    "Total Images": row_totals,
    "Accuracy (%)": class_accuracy
})

class_results = class_results.sort_values(
    by="Accuracy (%)",
    ascending=False
)

best_class = class_results.iloc[0]
weakest_class = class_results.iloc[-1]

# Model comparison
original_accuracy = 84.17
best_model_accuracy = overall_accuracy
improvement = best_model_accuracy - original_accuracy

# Create summary
summary = f"""
============================================================
       HandSign AI – ASL Recognition System
              MASTER MODEL EVALUATION REPORT
============================================================

Report Generated: {datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

1. OVERALL MODEL PERFORMANCE
------------------------------------------------------------
Model: Best CNN Model
Total ASL Classes: 24
Total Validation Images: {total_images}
Correct Predictions: {correct}
Incorrect Predictions: {incorrect}
Validation Accuracy: {overall_accuracy:.2f}%

2. MODEL COMPARISON
------------------------------------------------------------
Original CNN Model Accuracy: {original_accuracy:.2f}%
Best CNN Model Accuracy: {best_model_accuracy:.2f}%
Accuracy Improvement: {improvement:.2f} percentage points

3. CLASS-WISE PERFORMANCE
------------------------------------------------------------
Best Performing Class:
Letter: {best_class['ASL Letter']}
Accuracy: {best_class['Accuracy (%)']:.2f}%

Weakest Performing Class:
Letter: {weakest_class['ASL Letter']}
Accuracy: {weakest_class['Accuracy (%)']:.2f}%

4. CLASS-WISE ACCURACY DETAILS
------------------------------------------------------------
"""

for _, row in class_results.iterrows():
    summary += (
        f"{row['ASL Letter']}: "
        f"{row['Accuracy (%)']:.2f}% "
        f"({int(row['Correct Predictions'])}/"
        f"{int(row['Total Images'])})\n"
    )

summary += """
5. GENERATED EVALUATION FILES
------------------------------------------------------------
- confusion_matrix.csv
- confusion_matrix_original.csv
- best_model_confusion_matrix.png
- normalized_confusion_matrix.png
- class_wise_accuracy.png
- class_wise_accuracy.csv
- cnn_model_comparison.png
- cnn_model_comparison.csv

6. EVALUATION CONCLUSION
------------------------------------------------------------
The Best CNN Model achieved a validation accuracy of
{:.2f}% across 24 ASL alphabet classes.

The model performs differently across individual classes.
Further improvement should focus on classes with lower
recognition accuracy.

Note:
Validation accuracy is measured on the current validation
split. Independent testing is recommended to assess
generalization on unseen images.

============================================================
                    END OF REPORT
============================================================
""".format(overall_accuracy)

# Save master report
report_path = REPORT_DIR / "master_evaluation_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(summary)

# Save class-wise results
class_csv_path = REPORT_DIR / "master_class_performance.csv"
class_results.to_csv(class_csv_path, index=False)

# Display report summary
print(summary)

print("\nMaster evaluation report generated successfully!")
print("Text report saved to:", report_path)
print("Class performance CSV saved to:", class_csv_path)
