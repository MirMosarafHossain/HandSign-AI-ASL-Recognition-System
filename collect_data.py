
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from asl_utils import normalize_landmarks, draw_landmarks


# ==============================
# CONFIGURATION
# ==============================

OUT = Path("data/landmarks.csv")
HEADER = ["label"] + [f"f{i}" for i in range(63)]

CAMERA_INDEX = 0
MAX_NUM_HANDS = 1


# ==============================
# DATASET HEADER
# ==============================

def ensure_header():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if not OUT.exists() or OUT.stat().st_size == 0:
        with OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)

        print("New dataset created.")

    else:
        with OUT.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)

        if existing_header != HEADER:
            raise ValueError(
                "Dataset header does not match the expected "
                "63-feature format. Existing data was not changed."
            )

        print("Existing dataset found. Old samples will be preserved.")


# ==============================
# DATA COLLECTION
# ==============================

def main():

    ensure_header()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    current_label = "A"
    saved = 0

    cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("ERROR: Camera not found!")
        return

    print("\nASL DATA COLLECTION STARTED")
    print("---------------------------")
    print("A-Z     : Select letter")
    print("SPACE   : Save sample")
    print("ESC     : Close camera")
    print("---------------------------\n")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.6
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    print("ERROR: Cannot read camera frame.")
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                result = hands.process(rgb)

                features = None
                detected_hands = 0

                # --------------------------
                # HAND DETECTION
                # --------------------------

                if result.multi_hand_landmarks:

                    detected_hands = len(
                        result.multi_hand_landmarks
                    )

                    # Use first detected hand
                    hand = result.multi_hand_landmarks[0]

                    draw_landmarks(
                        frame,
                        hand,
                        mp_hands,
                        mp_draw
                    )

                    features = normalize_landmarks(hand)

                # --------------------------
                # DISPLAY INFORMATION
                # --------------------------

                cv2.putText(
                    frame,
                    f"Label: {current_label} | Saved: {saved}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Hands Detected: {detected_hands}",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                if features is not None:
                    status = "HAND READY"
                    color = (0, 255, 0)
                else:
                    status = "SHOW YOUR HAND"
                    color = (0, 0, 255)

                cv2.putText(
                    frame,
                    status,
                    (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    "A-Z: Select | SPACE: Save | ESC: Quit",
                    (10, 135),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "ASL Data Collector",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                # --------------------------
                # ESC = QUIT
                # --------------------------

                if key == 27:
                    print("Closing camera...")
                    break

                # --------------------------
                # SPACE = SAVE SAMPLE
                # --------------------------

                elif key == 32:

                    if features is None:
                        print(
                            "ERROR: No hand detected. "
                            "Sample not saved."
                        )

                    elif current_label in ("J", "Z"):
                        print(
                            "J and Z require motion-based "
                            "data collection."
                        )

                    elif len(features) != 63:
                        print(
                            "ERROR: Expected 63 features."
                        )

                    else:

                        with OUT.open(
                            "a",
                            newline="",
                            encoding="utf-8"
                        ) as f:

                            writer = csv.writer(f)

                            writer.writerow(
                                [current_label]
                                + features.tolist()
                            )

                        saved += 1

                        print(
                            f"SUCCESS: {current_label} saved. "
                            f"Session total: {saved}"
                        )

                # --------------------------
                # A-Z = SELECT LABEL
                # --------------------------

                elif key != 255:

                    pressed = chr(key).upper()

                    if pressed in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":

                        current_label = pressed

                        print(
                            "Selected label:",
                            current_label
                        )

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nData collection stopped.")
        print("Samples saved in:", OUT)


# ==============================
# PROGRAM ENTRY POINT
# ==============================

if __name__ == "__main__":
    main()
