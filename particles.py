"""
particles.py
------------
A tiny particle system so effects can look alive from frame to frame
instead of being pure closed-form math. Particles carry velocity and
fade out over their lifetime, giving trails, sparks, and embers real
motion instead of a static pulse.
"""

import cv2
import numpy as np


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size", "color", "drag")

    def __init__(self, x, y, vx, vy, life, size, color, drag=0.94):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = life
        self.max_life = life
        self.size = size
        self.color = color
        self.drag = drag

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= self.drag
        self.vy *= self.drag
        self.life -= dt
        return self.life > 0

    def draw(self, overlay):
        frac = max(0.0, self.life / self.max_life)
        r = max(1, int(self.size * frac))
        color = tuple(int(c * frac) for c in self.color)
        cv2.circle(overlay, (int(self.x), int(self.y)), r, color, -1,
                   lineType=cv2.LINE_AA)


class ParticleSystem:
    """Holds and steps a list of Particle objects."""

    def __init__(self):
        self.particles = []

    def emit(self, x, y, vx, vy, life, size, color, drag=0.94):
        self.particles.append(Particle(x, y, vx, vy, life, size, color, drag))

    def update(self, dt):
        self.particles = [p for p in self.particles if p.update(dt)]

    def draw(self, overlay):
        for p in self.particles:
            p.draw(overlay)

    def __len__(self):
        return len(self.particles)


def screen_flash(frame, color, alpha):
    """Full-frame additive flash. alpha in [0, 1]."""
    if alpha <= 0:
        return frame
    overlay = np.full_like(frame, color, dtype=np.uint8)
    overlay = (overlay.astype(np.float32) * alpha).astype(np.uint8)
    return cv2.add(frame, overlay)


def speed_lines(overlay, center, t, rng, n=14, max_len=220, color=(255, 255, 255)):
    """Manga-style radiating speed lines from a point, each at a fixed
    angle so they read as a burst rather than noise."""
    cx, cy = center
    for i in range(n):
        angle = (2 * np.pi * i / n) + rng.uniform(-0.05, 0.05)
        inner = 20 + 10 * np.sin(t * 6 + i)
        outer = inner + max_len * (0.4 + 0.6 * abs(np.sin(t * 3 + i * 1.7)))
        x1 = int(cx + np.cos(angle) * inner)
        y1 = int(cy + np.sin(angle) * inner)
        x2 = int(cx + np.cos(angle) * outer)
        y2 = int(cy + np.sin(angle) * outer)
        cv2.line(overlay, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)


def vignette_mask(h, w, strength=0.6):
    """Precompute a darkening vignette mask (float32, 0..1 keep-factor)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    max_d = np.hypot(cx, cy)
    d = np.hypot(xx - cx, yy - cy) / max_d
    mask = 1.0 - strength * np.clip(d, 0, 1) ** 2
    return mask[:, :, None]