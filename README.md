# HandSign AI – ASL Recognition System

A webcam-based ASL fingerspelling prototype using OpenCV, MediaPipe Hands and a Random Forest classifier.

## Important scope
- This starter recognizes **static handshape classes** that you collect and train yourself.
- ASL letters **J** and **Z** are movement-based; a single-frame classifier cannot reliably recognize them. Add a sequence model (LSTM/GRU/Temporal CNN) for those.
- ASL is a full language with grammar, facial expression and body movement. This project is an educational fingerspelling/selected-sign prototype, not a complete ASL-to-English translator.
- The app does not ship with a trained model or a dataset. You must collect examples and train it first.

## Requirements
Recommended: Python 3.10 or 3.11, webcam, Windows/macOS/Linux.

### Windows setup
```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.10` is unavailable, install Python 3.10/3.11 and retry.

## Step 1 â€” Collect your own data
Run:
```bash
python collect_data.py
```
- Keep your hand fully visible, well-lit and against a plain background.
- Press `A` through `Z` to choose the label currently being shown.
- Press `S` to save one landmark sample for that label.
- Collect at least 100â€“200 varied samples per static letter, across different distances/angles.
- Press `Q` to quit.
- For J and Z, do not collect them as ordinary static poses; they need motion-sequence support.

The collector writes rows to `data/landmarks.csv`.

## Step 2 â€” Train
```bash
python train_model.py
```
This creates `models/asl_rf.joblib` and prints a held-out test report. Aim for strong per-class precision/recall, not just overall accuracy.

## Step 3 â€” Run live recognition
```bash
python app.py
```
- Show one sign at a time and hold it steady.
- The app uses confidence and temporal voting to reduce flicker.
- Press `SPACE` to append the current stable letter to the sentence.
- Press `BACKSPACE` to remove the last character.
- Press `C` to clear the sentence.
- Press `ENTER` to add a space.
- Press `T` to speak the sentence (requires system TTS support).
- Press `Q` or `ESC` to quit.

## Data quality tips
- Collect samples from the same camera you will use for inference.
- Vary lighting, hand distance and orientation.
- Include left- and right-handed examples if you need both.
- Do not train on near-identical frames only; that causes overfitting.
- Test on a separate recording/person if possible.
- Never treat model confidence as proof that a prediction is correct.

## Limitations and next milestone
This starter recognizes static handshapes. To recognize moving signs such as J/Z or vocabulary signs, capture sequences of 21 landmarks over time and train a sequence model. Real ASL translation also requires language-level context and non-manual features; adding a word list to a static alphabet model does not create full translation.
Real-time American Sign Language (ASL) Aâ€“Z recognition system using Python, OpenCV, MediaPipe, and machine learning, with sentence formation and optional text-to-speech.

