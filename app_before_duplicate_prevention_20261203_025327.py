
from collections import deque, Counter
from pathlib import Path

import cv2
import mediapipe as mp
import joblib
import numpy as np

from asl_utils import normalize_landmarks, draw_landmarks
from sentence_manager import SentenceManager


# ==============================
# MODEL CONFIGURATION
# ==============================

MODEL_PATH = Path("models/asl_rf.joblib")
MOTION_MODEL_PATH = Path("models/asl_motion_rf.joblib")

CONFIDENCE_THRESHOLD = 0.75
MOTION_CONFIDENCE_THRESHOLD = 0.75

VOTE_WINDOW = 8
SEQUENCE_LENGTH = 30
MOTION_THRESHOLD = 0.01


# ==============================
# TEXT TO SPEECH
# ==============================

def speak(text):
    """Convert the generated sentence into spoken English."""

    if not isinstance(text, str) or not text.strip():
        print("No sentence available to speak.")
        return

    engine = None

    try:
        import pyttsx3

        engine = pyttsx3.init()

        # Select Microsoft Zira (English - US)
        voices = engine.getProperty("voices")

        if len(voices) >= 3:
            engine.setProperty("voice", voices[2].id)

        # Configure speech settings
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 1.0)

        # Speak the complete sentence
        engine.say(text.strip())
        engine.runAndWait()

        print("TTS completed successfully.")

    except Exception as exc:
        print(f"TTS unavailable: {exc}")

    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


# ==============================
# MAIN APPLICATION
# ==============================

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Static model missing: models/asl_rf.joblib"
        )

    if not MOTION_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Motion model missing: models/asl_motion_rf.joblib"
        )

    print("Loading Static ASL Model...")
    model = joblib.load(MODEL_PATH)

    print("Loading J/Z Motion Model...")
    motion_model = joblib.load(MOTION_MODEL_PATH)

    labels = model.classes_
    motion_labels = motion_model.classes_

    print("Both models loaded successfully!")

    votes = deque(maxlen=VOTE_WINDOW)
    motion_buffer = deque(maxlen=SEQUENCE_LENGTH)

    sentence_manager = SentenceManager()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError("Camera not found!")

    try:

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

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                result = hands.process(rgb)

                current = "—"
                confidence = 0.0
                detected_hands = 0

                motion_score = 0.0
                mode = "WAITING"

                # ==============================
                # HAND DETECTION
                # ==============================

                if result.multi_hand_landmarks:

                    detected_hands = len(
                        result.multi_hand_landmarks
                    )

                    for hand_landmarks in result.multi_hand_landmarks:

                        draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands,
                            mp_draw
                        )

                    hand = result.multi_hand_landmarks[0]

                    features = normalize_landmarks(hand)

                    if features is not None:

                        motion_buffer.append(
                            np.asarray(
                                features,
                                dtype=np.float32
                            )
                        )

                        # ==============================
                        # CHECK HAND MOVEMENT
                        # ==============================

                        if len(motion_buffer) == SEQUENCE_LENGTH:

                            sequence = np.asarray(
                                motion_buffer,
                                dtype=np.float32
                            )

                            differences = np.diff(
                                sequence,
                                axis=0
                            )

                            motion_score = float(
                                np.mean(np.abs(differences))
                            )

                        # ==============================
                        # MOTION MODEL: J AND Z
                        # ==============================

                        if (
                            len(motion_buffer) == SEQUENCE_LENGTH
                            and motion_score >= MOTION_THRESHOLD
                        ):

                            mode = "MOTION"

                            motion_features = np.asarray(
                                motion_buffer,
                                dtype=np.float32
                            ).reshape(1, -1)

                            motion_probs = motion_model.predict_proba(
                                motion_features
                            )[0]

                            motion_idx = int(
                                np.argmax(motion_probs)
                            )

                            motion_prediction = str(
                                motion_labels[motion_idx]
                            )

                            motion_confidence = float(
                                motion_probs[motion_idx]
                            )

                            if (
                                motion_confidence
                                >= MOTION_CONFIDENCE_THRESHOLD
                            ):

                                current = motion_prediction
                                confidence = motion_confidence

                            else:

                                current = "—"
                                confidence = motion_confidence

                        # ==============================
                        # STATIC MODEL
                        # ==============================

                        else:

                            mode = "STATIC"

                            probs = model.predict_proba(
                                [features]
                            )[0]

                            idx = int(np.argmax(probs))

                            current = str(labels[idx])
                            confidence = float(probs[idx])

                            if confidence < CONFIDENCE_THRESHOLD:
                                current = "—"

                        # ==============================
                        # VOTE SYSTEM
                        # ==============================

                        if current != "—":
                            votes.append(current)
                        else:
                            votes.append("?")

                    else:

                        motion_buffer.clear()
                        votes.append("?")

                else:

                    motion_buffer.clear()
                    votes.append("?")

                # ==============================
                # STABLE PREDICTION
                # ==============================

                valid = [
                    value for value in votes
                    if value != "?"
                ]

                stable = (
                    Counter(valid).most_common(1)[0][0]
                    if valid else "—"
                )

                # ==============================
                # DISPLAY INFORMATION
                # ==============================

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
                    f"Mode: {mode}",
                    (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 200, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Motion Score: {motion_score:.4f}",
                    (10, 128),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Hands Detected: {detected_hands}/2",
                    (10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Sentence: {sentence_manager.get_display_text()[-55:]}",
                    (10, 195),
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

                cv2.imshow(
                    "HandSign AI - ASL Recognition System",
                    frame
                )

                # ==============================
                # KEYBOARD CONTROLS
                # ==============================

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                elif key == 32:

                    if stable != "—":
                        sentence_manager.add_letter(stable)

                elif key in (10, 13):

                    sentence_manager.add_space()

                elif key in (8, 127):

                    sentence_manager.delete_last()

                elif key in (ord("c"), ord("C")):

                    sentence_manager.clear()

                elif key in (ord("t"), ord("T")):

                    speak(
                        sentence_manager.get_formatted_sentence()
                    )

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("HandSign AI stopped.")


if __name__ == "__main__":
    main()
