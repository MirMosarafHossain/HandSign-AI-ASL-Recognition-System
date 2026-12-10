
import ast
from pathlib import Path

import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = Path("data/motion_landmarks.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "asl_motion_rf.joblib"

def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    X = []
    y = []

    with DATA_PATH.open("r", encoding="utf-8", newline="") as f:
        import csv
        reader = csv.reader(f)

        for row_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(
                    f"Invalid CSV row {row_number}: expected 2 columns."
                )

            label = row[0].strip()
            sequence = ast.literal_eval(row[1])

            if label not in ("J", "Z"):
                raise ValueError(f"Unexpected label at row {row_number}: {label}")

            if len(sequence) != 30:
                raise ValueError(f"Row {row_number} does not contain 30 frames.")

            if any(len(frame) != 63 for frame in sequence):
                raise ValueError(f"Row {row_number} has invalid landmark values.")

            X.append(np.asarray(sequence, dtype=np.float32).flatten())
            y.append(label)

    return np.asarray(X), np.asarray(y)


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    print("Loading motion dataset...")
    X, y = load_dataset()

    print("Dataset shape:", X.shape)
    print("Class counts:", {label: int(np.sum(y == label)) for label in np.unique(y)})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining J/Z motion model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["J", "Z"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=["J", "Z"]))

    joblib.dump(model, MODEL_PATH)

    print("\nMotion model saved successfully:")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()
