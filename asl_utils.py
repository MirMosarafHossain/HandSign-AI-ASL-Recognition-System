import numpy as np

def normalize_landmarks(hand_landmarks):
    """Return 63 translation- and scale-normalized xyz features, or None."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
    if pts.shape != (21, 3):
        return None
    pts -= pts[0]  # wrist-relative coordinates
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale < 1e-6:
        return None
    pts /= scale
    return pts.flatten()

def draw_landmarks(frame, hand_landmarks, mp_hands, mp_draw):
    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
