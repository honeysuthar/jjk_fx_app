"""
seals.py
--------
Matches detected hand finger-states against known "seal" patterns.

  BOAR   - closed fist                  -> shockwave burst
  RAM    - index + middle up only       -> lightning arc
  TIGER  - both hands open, spread,
           brought close together       -> spinning energy sphere
  SNAKE  - hands clasped together       -> pulsing cursed-energy aura
  BIRD   - one open palm, fingers
           together, thumb tucked in    -> flame aura from palm

Tune the thresholds below (marked TUNE) if a seal isn't triggering
reliably for your webcam / hand size / lighting.
"""

from hand_tracking import hand_center, palms_distance

# TUNE: how close (in pixels, relative to frame width) two palms need to be
TIGER_MAX_DIST_RATIO = 0.45
SNAKE_MAX_DIST_RATIO = 0.12


def detect_seal(hands_data, w, h):
    """hands_data: list of (landmarks, handedness_label, states).
    Returns (seal_name, info_dict) or (None, {})."""

    if len(hands_data) == 0:
        return None, {}

    if len(hands_data) == 2:
        (lm1, _, s1), (lm2, _, s2) = hands_data
        dist, c1, c2 = palms_distance(lm1, lm2, w, h)

        both_open = all(s1.values()) and all(s2.values())

        if both_open and dist < w * TIGER_MAX_DIST_RATIO:
            return "TIGER", {"c1": c1, "c2": c2, "dist": dist}

        if dist < w * SNAKE_MAX_DIST_RATIO:
            return "SNAKE", {"c1": c1, "c2": c2, "dist": dist}

    # Single-hand seals (use the first hand found)
    lm, label, s = hands_data[0]
    center = hand_center(lm, w, h)

    if not any(s.values()):
        return "BOAR", {"center": center}

    if s["index"] and s["middle"] and not s["ring"] and not s["pinky"] and not s["thumb"]:
        return "RAM", {"center": center}

    if s["index"] and s["middle"] and s["ring"] and s["pinky"] and not s["thumb"]:
        return "BIRD", {"center": center}

    return None, {}