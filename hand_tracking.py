"""
hand_tracking.py
----------------
Wraps mediapipe Hands and extracts simple per-finger extended/curled
states, plus hand-center helpers used by seal detection.
"""

import math
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]  # joint below the tip, used for curl check


def create_hands(max_num_hands=2, detection_conf=0.6, tracking_conf=0.6):
    """Factory for a configured mediapipe Hands instance (use as a
    context manager: `with create_hands() as hands: ...`)."""
    return mp_hands.Hands(
        model_complexity=1,
        max_num_hands=max_num_hands,
        min_detection_confidence=detection_conf,
        min_tracking_confidence=tracking_conf,
    )


def finger_states(hand_landmarks, handedness_label):
    """Return {finger_name: True/False} for extended/curled, using
    normalized (0..1) landmark coordinates."""
    lm = hand_landmarks.landmark
    states = {}

    # Thumb moves sideways rather than up/down, and mirrors by handedness.
    if handedness_label == "Right":
        states["thumb"] = lm[4].x < lm[3].x
    else:
        states["thumb"] = lm[4].x > lm[3].x

    names = ["index", "middle", "ring", "pinky"]
    for name, tip, pip in zip(names, FINGER_TIPS[1:], FINGER_PIPS[1:]):
        states[name] = lm[tip].y < lm[pip].y

    return states


def hand_center(hand_landmarks, w, h):
    lm = hand_landmarks.landmark
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    return int(sum(xs) / len(xs) * w), int(sum(ys) / len(ys) * h)


def palms_distance(landmarks_a, landmarks_b, w, h):
    c1 = hand_center(landmarks_a, w, h)
    c2 = hand_center(landmarks_b, w, h)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1]), c1, c2


def process_frame(hands, rgb_frame):
    """Run mediapipe on an RGB frame and return a list of
    (landmarks, handedness_label, finger_states_dict) tuples."""
    results = hands.process(rgb_frame)
    hands_data = []
    if results.multi_hand_landmarks:
        for lm, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            label = handedness.classification[0].label  # "Left" / "Right"
            states = finger_states(lm, label)
            hands_data.append((lm, label, states))
    return hands_data, results