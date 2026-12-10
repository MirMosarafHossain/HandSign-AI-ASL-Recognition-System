
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# Reports folder
REPORT_DIR = Path("reports")

# Model evaluation results
models = [
    "Original CNN Model",
    "Best CNN Model"
]

accuracies = [84.17, 84.69]

# Calculate improvement
improvement = accuracies[1] - accuracies[0]

# Create comparison DataFrame
comparison = pd.DataFrame({
    "Model": models,
    "Validation Accuracy (%)": accuracies
})

# Display results
print("\nCNN MODEL PERFORMANCE COMPARISON")
print(comparison.to_string(index=False))

print(f"\nAccuracy Improvement: {improvement:.2f} percentage points")

# Create bar chart
plt.figure(figsize=(10, 7))

bars = plt.bar(
    models,
    accuracies,
    width=0.5
)

# Add accuracy labels
for bar, value in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.15,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=12
    )

plt.title(
    "HandSign AI – ASL Recognition System\n"
    "Original vs Best CNN Model",
    fontsize=15,
    pad=18
)

plt.xlabel("CNN Models", fontsize=12)
plt.ylabel("Validation Accuracy (%)", fontsize=12)

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save comparison graph
graph_path = REPORT_DIR / "cnn_model_comparison.png"

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save comparison CSV
csv_path = REPORT_DIR / "cnn_model_comparison.csv"
comparison.to_csv(csv_path, index=False)

print("\nModel comparison completed successfully!")
print("Comparison graph saved to:", graph_path)
print("Comparison report saved to:", csv_path)
