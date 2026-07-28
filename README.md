## 🥋 JJK Hand Seal FX

A real-time computer vision app that turns your webcam into an anime battle scene — hold up hand seals (Naruto/Jujutsu Kaisen-style finger combinations) and trigger fully procedural energy effects rendered live over your video feed.

**[demo GIF/video goes here]**

### How it works
- **Hand tracking**: [MediaPipe Hands](https://developers.google.com/mediapipe) extracts 21 landmarks per hand at 20+ FPS; per-finger extended/curled states are derived from landmark geometry (joint angles, thumb lateral position by handedness).
- **Gesture recognition**: A rule-based classifier maps finger states (and, for two-handed seals, inter-palm distance) to five seals — Boar, Ram, Tiger, Snake, and Bird.
- **Procedural VFX**: No pre-rendered assets — every effect (fractal lightning via recursive midpoint displacement, particle systems with drag/decay physics, dynamic vignetting, additive glow/bloom) is generated with OpenCV/NumPy in real time.
- **Smooth state transitions**: An `EffectState` fade system blends effects in/out over ~0.2s to prevent flicker from noisy per-frame gesture detection, instead of snapping effects on/off instantly.

### Seals

| Seal | Gesture | Effect |
|---|---|---|
| Boar | Closed fist | Golden shockwave burst with fracturing energy cracks |
| Ram | Index + middle up | Full-screen fractal lightning storm |
| Tiger | Both hands open, brought together | Cosmic portal with spinning six-pointed star |
| Snake | Hands clasped | Cursed-energy aura with wireframe snakes |
| Bird | One open palm | Full-screen inferno with meteor shower |

### Tech stack
Python · OpenCV · MediaPipe · NumPy

### Run it
```
pip install -r requirements.txt
python main.py
```
`l` toggle landmarks · `d` toggle debug label · `r` record to MP4 · `q` quit

Run `python make_contact_sheet.py` for a static preview of all five effects without a webcam.
