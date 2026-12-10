
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
REPORT_DIR = Path("reports")

# Actual ASL class labels
class_names = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

# Load confusion matrix without treating first row as header
matrix_path = REPORT_DIR / "confusion_matrix.csv"
cm = pd.read_csv(matrix_path, header=None).values

# Validate matrix
if cm.shape != (24, 24):
    raise ValueError(f"Expected 24x24 matrix, got {cm.shape}")

if cm.sum() != 960:
    raise ValueError(f"Expected 960 predictions, got {cm.sum()}")

# Create heatmap
plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5,
    linecolor="white"
)

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Best CNN Model Confusion Matrix (Accuracy: 84.69%)",
    fontsize=17,
    pad=20
)

plt.xlabel("Predicted ASL Letter", fontsize=13)
plt.ylabel("Actual ASL Letter", fontsize=13)

plt.xticks(rotation=0, fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()

# Save heatmap
output_path = REPORT_DIR / "best_model_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Visualization completed successfully!")
print("Matrix shape:", cm.shape)
print("Total predictions:", cm.sum())
print("Heatmap saved to:", output_path)
