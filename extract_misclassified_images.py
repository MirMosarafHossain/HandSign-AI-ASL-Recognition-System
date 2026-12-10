
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path("data/asl_image_dataset")
MODEL_PATH = Path("models/asl_cnn_best.keras")
REPORT_DIR = Path("reports")

OUTPUT_DIR = REPORT_DIR / "misclassified_images_verified"
CSV_PATH = REPORT_DIR / "misclassified_images_verified.csv"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

class_names = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

# --------------------------------------------------
# CHECK FILES
# --------------------------------------------------

if not DATASET_DIR.exists():
    raise FileNotFoundError("Dataset folder not found!")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Best CNN model not found!")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading best CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# --------------------------------------------------
# LOAD VALIDATION DATASET
# --------------------------------------------------

print("\nLoading validation dataset...")

train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.20,
    subset="both",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    interpolation="bilinear"
)

if list(val_ds.class_names) != class_names:
    raise ValueError("Dataset class order does not match model classes!")

validation_paths = list(val_ds.file_paths)

# --------------------------------------------------
# PREDICTION USING SAME RESIZE METHOD
# --------------------------------------------------

print("\nPredicting validation images...")

records = []

for image_path in validation_paths:

    image_path = Path(image_path)

    actual_letter = image_path.parent.name

    if actual_letter not in class_names:
        raise ValueError(f"Unknown class: {actual_letter}")

    # Read original image
    image_bytes = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    # Match TensorFlow dataset bilinear resizing
    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    image = tf.cast(image, tf.float32)
    image = tf.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
    predicted_letter = class_names[predicted_index]

    confidence = float(prediction[predicted_index]) * 100

    if actual_letter != predicted_letter:

        folder_name = (
            f"Actual_{actual_letter}_Predicted_{predicted_letter}"
        )

        destination_folder = OUTPUT_DIR / folder_name
        destination_folder.mkdir(parents=True, exist_ok=True)

        destination_path = destination_folder / image_path.name

        shutil.copy2(image_path, destination_path)

        records.append({
            "Image Name": image_path.name,
            "Actual Letter": actual_letter,
            "Predicted Letter": predicted_letter,
            "Confidence (%)": round(confidence, 2),
            "Original Path": str(image_path),
            "Review Copy Path": str(destination_path)
        })

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

error_df = pd.DataFrame(records)

error_df.to_csv(CSV_PATH, index=False)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

total_images = len(validation_paths)
incorrect = len(error_df)
correct = total_images - incorrect

accuracy = correct / total_images * 100 if total_images else 0

print("\nVERIFIED IMAGE EXTRACTION SUMMARY")
print("----------------------------------")
print("Total Validation Images:", total_images)
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)
print(f"Validation Accuracy: {accuracy:.2f}%")

print("\nOUTPUT FILES")
print("----------------------------------")
print("CSV:", CSV_PATH)
print("Images:", OUTPUT_DIR)

if incorrect:
    print("\nTOP 10 MISCLASSIFICATION PAIRS")

    summary = (
        error_df.groupby(
            ["Actual Letter", "Predicted Letter"]
        )
        .size()
        .sort_values(ascending=False)
        .head(10)
    )

    print(summary.to_string())

print("\nExtraction completed successfully!")
