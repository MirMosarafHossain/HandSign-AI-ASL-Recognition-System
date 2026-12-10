
from pathlib import Path
import tensorflow as tf
import numpy as np

MODEL_PATH = Path("models/asl_cnn_best.keras")
DATA_DIR = Path("data/asl_image_dataset")

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
    'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q',
    'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y'
]


def main():
    print("Loading CNN model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("CNN model loaded successfully!")

    correct = 0
    total = 0

    print("\n========== INDIVIDUAL ALPHABET TEST ==========\n")

    for letter in CLASS_NAMES:

        image_folder = DATA_DIR / letter

        images = sorted(image_folder.glob("*"))

        if not images:
            print(f"{letter}: No image found!")
            continue

        image_path = images[0]

        image = tf.keras.utils.load_img(
            image_path,
            target_size=IMAGE_SIZE
        )

        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)

        predicted_index = np.argmax(predictions[0])
        predicted_letter = CLASS_NAMES[predicted_index]

        confidence = predictions[0][predicted_index] * 100

        is_correct = predicted_letter == letter

        total += 1
        if is_correct:
            correct += 1

        print("-----------------------------------")
        print(f"Actual Alphabet:    {letter}")
        print(f"Predicted Alphabet: {predicted_letter}")
        print(f"Confidence:         {confidence:.2f}%")
        print(f"Result:             {'PASS' if is_correct else 'FAIL'}")

    print("\n========== FINAL TEST SUMMARY ==========")
    print(f"Total Tested: {total}")
    print(f"Correct:      {correct}")
    print(f"Incorrect:    {total - correct}")

    if total > 0:
        print(f"Accuracy:     {(correct / total) * 100:.2f}%")

    print("========================================")


if __name__ == "__main__":
    main()
