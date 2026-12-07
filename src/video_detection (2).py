"""
video_detection.py
------------------
Detect objects in a video file or the laptop webcam without the GUI.
Run from the project root:
    python -m src.video_detection                 -> webcam
    python -m src.video_detection my_video.mp4    -> video file
Press  q  to quit.
"""
import os
import sys
import time
import cv2
from src import config
from src.detector import ObjectDetector


def open_source(source=None):
    """Open webcam (source=None) or a video file."""
    if source is None:
        if os.name == "nt":   # CAP_DSHOW makes webcam start faster on Windows
            return cv2.VideoCapture(config.WEBCAM_INDEX, cv2.CAP_DSHOW)
        return cv2.VideoCapture(config.WEBCAM_INDEX)
    return cv2.VideoCapture(source)


def run(source=None):
    detector = ObjectDetector()
    cap = open_source(source)
    if not cap.isOpened():
        print("Error: cannot open video source.")
        return

    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result, labels = detector.detect(frame)

        now = time.time()
        fps = 1 / (now - prev) if now > prev else 0
        prev = now
        cv2.putText(result, f"FPS: {fps:.1f}  Objects: {len(labels)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Object Detection (press q to quit)", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
