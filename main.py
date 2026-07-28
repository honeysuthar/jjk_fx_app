"""
main.py
-------
JJK-style Hand Seal FX — webcam app entry point.

Run with:  python main.py

Controls:
  q - quit
  l - toggle landmark/skeleton overlay
  r - start/stop recording to jjk_fx_output.mp4
  d - toggle debug text (shows detected seal name)
"""

import random
import time

import cv2

from hand_tracking import create_hands, process_frame, mp_hands, mp_drawing
from seals import detect_seal
from effects import EffectState


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    show_landmarks = False
    show_debug = True
    recording = False
    writer = None

    effect_state = EffectState()
    start_time = time.time()
    prev_t = 0.0

    with create_hands() as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            t = time.time() - start_time
            dt = max(0.001, t - prev_t)
            prev_t = t

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands_data, results = process_frame(hands, rgb)

            if show_landmarks and results.multi_hand_landmarks:
                for lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            seal, info = detect_seal(hands_data, w, h)

            effect_state.update(seal, info, t, dt, w, h)
            frame = effect_state.render(frame)

            if show_debug:
                label = seal if seal else "no seal"
                cv2.putText(frame, f"Seal: {label}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                            cv2.LINE_AA)
                cv2.putText(frame, "q:quit  l:landmarks  r:record  d:debug",
                            (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (200, 200, 200), 1, cv2.LINE_AA)

            if recording and writer is not None:
                writer.write(frame)
                cv2.circle(frame, (w - 30, 30), 10, (0, 0, 255), -1)

            cv2.imshow("JJK Hand Seal FX", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('l'):
                show_landmarks = not show_landmarks
            elif key == ord('d'):
                show_debug = not show_debug
            elif key == ord('r'):
                if not recording:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter("jjk_fx_output.mp4", fourcc, 20.0, (w, h))
                    recording = True
                    print("Recording started -> jjk_fx_output.mp4")
                else:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                    print("Recording stopped.")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()