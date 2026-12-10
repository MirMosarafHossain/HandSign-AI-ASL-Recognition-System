
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
    raise ValueError(f"Expected 24x24 matrix, got {cm.shape}")

if cm.sum() != 960:
    raise ValueError(f"Expected 960 predictions, got {cm.sum()}")

# Normalize each row into percentages
row_totals = cm.sum(axis=1, keepdims=True)
normalized_cm = np.divide(
    cm,
    row_totals,
    out=np.zeros_like(cm, dtype=float),
    where=row_totals != 0
) * 100

# Create normalized heatmap
plt.figure(figsize=(18, 15))

sns.heatmap(
    normalized_cm,
    annot=True,
    fmt=".1f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    vmin=0,
    vmax=100,
    linewidths=0.5,
    linecolor="white"
)

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Normalized Confusion Matrix (Best CNN Model)",
    fontsize=17,
    pad=20
)

plt.xlabel("Predicted ASL Letter", fontsize=13)
plt.ylabel("Actual ASL Letter", fontsize=13)

plt.xticks(rotation=0, fontsize=11)
plt.yticks(rotation=0, fontsize=11)

plt.tight_layout()

# Save normalized heatmap
output_path = REPORT_DIR / "normalized_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Normalized Confusion Matrix generated successfully!")
print("Matrix shape:", normalized_cm.shape)
print("Total validation images:", cm.sum())
print("Heatmap saved to:", output_path)

# Print class-wise accuracy
print("\nClass-wise Recognition Accuracy:")

for i, label in enumerate(class_names):
    print(f"{label}: {normalized_cm[i][i]:.2f}%")
