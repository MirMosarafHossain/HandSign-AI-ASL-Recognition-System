
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from asl_utils import normalize_landmarks, draw_landmarks

OUT = Path("data/motion_landmarks.csv")

CAMERA_INDEX = 0
SEQUENCE_LENGTH = 30


def main():

    OUT.parent.mkdir(parents=True, exist_ok=True)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    current_label = "Z"
    saved = 0
    recording = False
    sequence = []

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Camera not found!")
        return

    print("\nJ/Z MOTION DATA COLLECTION")
    print("--------------------------")
    print("J or Z : Select letter")
    print("SPACE  : Start recording")
    print("ESC    : Exit")
    print("--------------------------")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.6
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    print("Camera frame error.")
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                result = hands.process(rgb)

                features = None

                if result.multi_hand_landmarks:

                    hand = result.multi_hand_landmarks[0]

                    draw_landmarks(
                        frame, hand, mp_hands, mp_draw
                    )

                    features = normalize_landmarks(hand)

                if recording:

                    if features is not None and len(features) == 63:
                        sequence.append(features.tolist())

                    if len(sequence) >= SEQUENCE_LENGTH:

                        with OUT.open(
                            "a",
                            newline="",
                            encoding="utf-8"
                        ) as f:

                            writer = csv.writer(f)

                            writer.writerow([
                                current_label,
                                sequence
                            ])

                        saved += 1
                        print(
                            f"SUCCESS: {current_label} motion saved. "
                            f"Total: {saved}"
                        )

                        sequence = []
                        recording = False

                    elif features is None:
                        print("Hand lost. Recording cancelled.")
                        sequence = []
                        recording = False

                status = (
                    f"RECORDING: {len(sequence)}/{SEQUENCE_LENGTH}"
                    if recording else "READY"
                )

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
                    status,
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255) if recording else (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "J/Z: Select | SPACE: Record | ESC: Quit",
                    (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )

                cv2.imshow("J-Z Motion Collector", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == 27:
                    print("Closing camera...")
                    break

                elif key == 32 and not recording:

                    if features is None:
                        print("ERROR: Show your hand first.")
                    else:
                        sequence = []
                        recording = True
                        print(
                            f"Recording {current_label} motion..."
                        )

                elif key in (ord("J"), ord("j")):
                    if not recording:
                        current_label = "J"
                        print("Selected: J")

                elif key in (ord("Z"), ord("z")):
                    if not recording:
                        current_label = "Z"
                        print("Selected: Z")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Motion collection stopped.")
        print("Dataset:", OUT)


if __name__ == "__main__":
    main()
