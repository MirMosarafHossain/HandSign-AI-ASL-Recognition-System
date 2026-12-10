
from collections import deque, Counter
from pathlib import Path

import cv2
import mediapipe as mp
import joblib

from asl_utils import normalize_landmarks, draw_landmarks

MODEL_PATH = Path("models/asl_rf.joblib")
CONFIDENCE_THRESHOLD = 0.75
VOTE_WINDOW = 8


def speak(text):
    if not text.strip():
        return

    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"TTS unavailable: {exc}")


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model missing. Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)
    labels = model.classes_

    votes = deque(maxlen=VOTE_WINDOW)
    sentence = ""

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError("Camera not found!")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = hands.process(rgb)

            current = "—"
            confidence = 0.0

            detected_hands = 0

            if result.multi_hand_landmarks:

                detected_hands = len(result.multi_hand_landmarks)

                # Draw ALL detected hands
                for hand_landmarks in result.multi_hand_landmarks:

                    draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands,
                        mp_draw
                    )

                # Current model predicts using first hand only
                hand = result.multi_hand_landmarks[0]

                features = normalize_landmarks(hand)

                if features is not None:

                    probs = model.predict_proba([features])[0]

                    idx = int(probs.argmax())

                    current = str(labels[idx])
                    confidence = float(probs[idx])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        votes.append(current)
                    else:
                        votes.append("?")

                else:
                    votes.append("?")

            else:
                votes.append("?")

            valid = [v for v in votes if v != "?"]

            stable = (
                Counter(valid).most_common(1)[0][0]
                if valid else "—"
            )

            # Display predictions
            cv2.putText(
                frame,
                f"Prediction: {current} ({confidence:.0%})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Stable: {stable}",
                (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Hands Detected: {detected_hands}/2",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Sentence: {sentence[-55:]}",
                (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "SPACE: Add | ENTER: Space | BACKSPACE: Delete | C: Clear | T: Speak | Q: Quit",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

            cv2.imshow("ASL Sign Language Detection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            elif key == 32:

                if stable != "—":
                    sentence += stable

            elif key in (10, 13):
                sentence += " "

            elif key in (8, 127):
                sentence = sentence[:-1]

            elif key in (ord('c'), ord('C')):
                sentence = ""

            elif key in (ord('t'), ord('T')):
                speak(sentence)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
