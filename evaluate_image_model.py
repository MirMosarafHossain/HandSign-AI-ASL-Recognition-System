
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Dataset settings
DATA_DIR = "data/asl_image_dataset"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Load validation dataset
print("\nLoading validation dataset...\n")

_, val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.20,
    subset="both",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

class_names = val_ds.class_names

# Load trained CNN model
print("\nLoading trained CNN model...\n")

model = tf.keras.models.load_model(
    "models/asl_cnn_model.keras"
)

# Get actual and predicted labels
y_true = []
y_pred = []

for images, labels in val_ds:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)

print("\n========== FULL VALIDATION RESULTS ==========")
print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")
print(f"Correct Predictions: {sum(np.array(y_true) == np.array(y_pred))}")
print(f"Total Validation Images: {len(y_true)}")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_true,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# Save confusion matrix
Path("reports").mkdir(exist_ok=True)

np.savetxt(
    "reports/confusion_matrix_original.csv",
    cm,
    delimiter=",",
    fmt="%d"
)

print("\nConfusion matrix saved to reports/confusion_matrix_original.csv")

