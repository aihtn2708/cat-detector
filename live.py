"""
Live webcam cat identification.

    python live.py                 # default webcam
    python live.py --camera 1      # another camera
    python live.py --threshold 0.8 # stricter (says "Not sure" more)

Keys:  Q / Esc = quit    S = save snapshot    + / - = stricter / looser "Unknown"
"""
import argparse
import platform
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import core


class Smoother:
    """Averages each cat's scores over the last few frames so labels don't flicker."""

    def __init__(self, history: int = 8):
        self.tracks: list[dict] = []
        self.history = history

    def update(self, dets: list[core.Detection]) -> None:
        new_tracks = []
        for d in dets:
            if d.scores is None:
                continue
            best = max(self.tracks, key=lambda t: core.iou(t["box"], d.box), default=None)
            if best is not None and core.iou(best["box"], d.box) > 0.3:
                self.tracks.remove(best)
                hist = best["hist"]
            else:
                hist = deque(maxlen=self.history)
            hist.append(d.scores)
            new_tracks.append({"box": d.box, "hist": hist})
            d.scores = np.mean(hist, axis=0)
        self.tracks = new_tracks


def open_camera(index: int) -> cv2.VideoCapture:
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)   # opens much faster on Windows
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="webcam index (0, 1, ...)")
    ap.add_argument("--threshold", type=float, default=core.UNKNOWN_THRESHOLD,
                    help="min confidence (0-1) before naming a cat")
    ap.add_argument("--conf", type=float, default=core.DETECT_CONFIDENCE)
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()

    print("Loading models (first run downloads ~20 MB)...")
    brain = core.CatBrain()
    if not brain.trained:
        print("!! No trained model yet - cats will be detected but not named.")
        print("   Run the app (python app.py), add photos and press Train.")
    else:
        print(f"Knows: {', '.join(brain.names)}")

    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam #{args.camera}. Try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.width * 9 // 16)

    snaps = Path(__file__).parent / "snapshots"
    smoother = Smoother()
    threshold = args.threshold
    fps, t_prev = 0.0, time.time()
    win = "Cat detector  (Q = quit, S = snapshot, +/- = threshold)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Webcam stopped sending frames.")
            break

        dets = brain.identify(frame, conf=args.conf, threshold=0.0)
        smoother.update(dets)
        for d in dets:                       # final label from smoothed scores
            if d.scores is not None:
                d.name, d.score = brain.decide(d.scores, threshold)

        view = core.draw(frame, dets, brain.names)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(view, f"{fps:4.1f} FPS  threshold {threshold:.2f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            snaps.mkdir(exist_ok=True)
            path = snaps / time.strftime("cat_%Y%m%d_%H%M%S.jpg")
            core.save_image(view, path)
            print(f"Saved {path}")
        if key in (ord("+"), ord("=")):
            threshold = min(0.99, threshold + 0.05)
        if key in (ord("-"), ord("_")):
            threshold = max(0.0, threshold - 0.05)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
