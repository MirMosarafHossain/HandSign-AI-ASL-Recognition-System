from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/landmarks.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def main():
    if not DATA.exists():
        raise FileNotFoundError("data/landmarks.csv not found. Run collect_data.py first.")
    df = pd.read_csv(DATA)
    if df.empty or df["label"].nunique() < 2:
        raise ValueError("Collect examples for at least two different letters before training.")
    counts = df["label"].value_counts()
    too_small = counts[counts < 5]
    if not too_small.empty:
        raise ValueError(f"Need at least 5 samples per class for a stratified split. Low counts: {too_small.to_dict()}")

    X = df.drop(columns=["label"]).values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=350, class_weight="balanced",
                               random_state=42, n_jobs=-1)
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, zero_division=0))
    joblib.dump(model, MODEL_DIR / "asl_rf.joblib")
    print("Saved model to models/asl_rf.joblib")

if __name__ == "__main__":
    main()
