"""
make_contact_sheet.py
----------------------
Renders every effect at a fixed time/frame onto a blank background and
tiles them into a single preview image — no webcam needed.

Run with:  python make_contact_sheet.py
Produces:  effects_contact_sheet.png
"""

import random

import cv2
import numpy as np

from effects import (
    fx_boar_shockwave,
    fx_ram_lightning,
    fx_tiger_sphere,
    fx_snake_aura,
    fx_bird_flame,
)

W, H = 480, 360
BG_COLOR = (40, 40, 40)


def blank():
    frame = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)
    return frame


def label(frame, text):
    cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    rng = random.Random(7)
    t = 0.3  # fixed "time" so effects render at a representative phase

    center = (W // 2, H // 2 + 20)
    left = (W // 3, H // 2)
    right = (2 * W // 3, H // 2)

    tiles = [
        ("BOAR - fist", fx_boar_shockwave(blank(), center, t, rng)),
        ("RAM - lightning", fx_ram_lightning(blank(), center, t, rng)),
        ("TIGER - sphere", fx_tiger_sphere(blank(), left, right, t)),
        ("SNAKE - aura", fx_snake_aura(blank(), left, right, t)),
        ("BIRD - flame", fx_bird_flame(blank(), center, t, rng)),
    ]

    labeled_tiles = [label(frame.copy(), name) for name, frame in tiles]

    # Simple 3-column grid, pad the last row if needed
    cols = 3
    rows = (len(labeled_tiles) + cols - 1) // cols
    pad_tile = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)
    while len(labeled_tiles) < rows * cols:
        labeled_tiles.append(pad_tile)

    row_imgs = []
    for r in range(rows):
        row = np.hstack(labeled_tiles[r * cols:(r + 1) * cols])
        row_imgs.append(row)
    sheet = np.vstack(row_imgs)

    cv2.imwrite("effects_contact_sheet.png", sheet)
    print("Saved effects_contact_sheet.png")


if __name__ == "__main__":
    main()
