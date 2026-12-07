"""
gui.py
------
Tkinter user interface for the Object Detection System.
Features: image detection, video detection, live webcam detection,
confidence slider, live object count and saving of results.
"""
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import Counter

import cv2
from PIL import Image, ImageTk

from src import config
from src.detector import ObjectDetector
from src.image_detection import detect_image
from src.video_detection import open_source

# ---------- colours / fonts for a dark modern look ----------
BG = "#1e1e2e"
PANEL = "#2a2a3d"
ACCENT = "#7aa2f7"
GREEN = "#9ece6a"
RED = "#f7768e"
TEXT = "#e0e0f0"
FONT = ("Segoe UI", 11)
FONT_BOLD = ("Segoe UI", 11, "bold")


class DetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection System - Python & OpenCV")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.detector = ObjectDetector()    # may raise FileNotFoundError
        self.cap = None                     # video / webcam capture
        self.writer = None                  # saves processed video
        self.running = False
        self.last_result = None             # last annotated frame (for Save)
        self.last_time = time.time()
        self.photo = None                   # keep reference so image is not garbage-collected

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # Title bar
        tk.Label(self.root, text="OBJECT DETECTION SYSTEM", bg=ACCENT, fg="#101020",
                 font=("Segoe UI", 18, "bold"), pady=8).pack(fill="x")

        body = tk.Frame(self.root, bg=BG)
        body.pack(padx=12, pady=10)

        # ---- Left control panel ----
        left = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))

        self._button(left, "Detect Image", self.detect_from_image, ACCENT)
        self._button(left, "Detect Video", self.detect_from_video, ACCENT)
        self._button(left, "Start Webcam", self.detect_from_webcam, GREEN)
        self._button(left, "Stop", self.stop, RED)
        self._button(left, "Save Snapshot", self.save_snapshot, "#e0af68")

        tk.Label(left, text="Confidence threshold", bg=PANEL, fg=TEXT,
                 font=FONT).pack(pady=(18, 0))
        self.conf_slider = tk.Scale(left, from_=10, to=90, orient="horizontal",
                                    bg=PANEL, fg=TEXT, highlightthickness=0,
                                    troughcolor=BG, command=self._on_slider)
        self.conf_slider.set(int(config.CONF_THRESHOLD * 100))
        self.conf_slider.pack(fill="x")

        tk.Label(left, text="Detected objects", bg=PANEL, fg=TEXT,
                 font=FONT_BOLD).pack(pady=(18, 4))
        self.count_box = tk.Text(left, width=22, height=10, bg=BG, fg=GREEN,
                                 font=("Consolas", 11), relief="flat")
        self.count_box.pack()
        self.count_box.configure(state="disabled")

        # ---- Right display area ----
        right = tk.Frame(body, bg="black", width=config.DISPLAY_WIDTH,
                         height=config.DISPLAY_HEIGHT)
        right.grid(row=0, column=1)
        right.pack_propagate(False)
        self.display = tk.Label(right, bg="black", fg="#888",
                                text="Choose an option on the left to start",
                                font=("Segoe UI", 14))
        self.display.pack(expand=True)

        # ---- Status bar ----
        self.status = tk.Label(self.root, text="Ready", anchor="w", bg=PANEL,
                               fg=TEXT, font=FONT, padx=10, pady=4)
        self.status.pack(fill="x", side="bottom")

    def _button(self, parent, text, command, color):
        tk.Button(parent, text=text, command=command, bg=color, fg="#101020",
                  font=FONT_BOLD, relief="flat", width=18, pady=6,
                  cursor="hand2").pack(pady=5)

    def _on_slider(self, value):
        self.detector.conf_threshold = int(value) / 100

    # ----------------------------------------------------------- display
    def show_frame(self, frame_bgr):
        """Resize frame to fit the display area and show it."""
        h, w = frame_bgr.shape[:2]
        scale = min(config.DISPLAY_WIDTH / w, config.DISPLAY_HEIGHT / h)
        resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.display.configure(image=self.photo, text="")

    def update_counts(self, labels):
        counts = Counter(labels)
        self.count_box.configure(state="normal")
        self.count_box.delete("1.0", "end")
        if counts:
            for name, number in counts.most_common():
                self.count_box.insert("end", f"{name:<14}: {number}\n")
        else:
            self.count_box.insert("end", "No objects found")
        self.count_box.configure(state="disabled")

    # ------------------------------------------------------------- image
    def detect_from_image(self):
        self.stop()
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        try:
            result, labels, saved = detect_image(self.detector, path)
        except Exception as err:
            messagebox.showerror("Error", str(err))
            return
        self.last_result = result
        self.show_frame(result)
        self.update_counts(labels)
        self.status.config(text=f"{len(labels)} object(s) found. Saved to {saved}")

    # ------------------------------------------------------------- video
    def detect_from_video(self):
        self.stop()
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        self._start_capture(path, save_output=True)

    # ------------------------------------------------------------ webcam
    def detect_from_webcam(self):
        self.stop()
        self._start_capture(None, save_output=False)

    def _start_capture(self, source, save_output):
        self.cap = open_source(source)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open the video source / webcam.")
            self.cap = None
            return

        # Prepare a writer so the processed video is saved in outputs/
        self.writer = None
        if save_output:
            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            name = os.path.splitext(os.path.basename(source))[0]
            out_path = os.path.join(config.OUTPUT_DIR, f"{name}_detected.mp4")
            self.writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                          fps, (w, h))
            self.status.config(text=f"Processing video... saving to {out_path}")
        else:
            self.status.config(text="Webcam running...")

        self.running = True
        self._update_frame()

    def _update_frame(self):
        """Read one frame, detect, show it, then schedule itself again."""
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:                       # end of video
            self.stop()
            self.status.config(text="Finished. Output video saved in the outputs folder.")
            return

        result, labels = self.detector.detect(frame)

        now = time.time()
        fps = 1 / (now - self.last_time) if now > self.last_time else 0
        self.last_time = now
        cv2.putText(result, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if self.writer is not None:
            self.writer.write(result)
        self.last_result = result
        self.show_frame(result)
        self.update_counts(labels)
        self.root.after(1, self._update_frame)   # call again after 1 ms

    # --------------------------------------------------------- stop/save
    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.status.config(text="Stopped")

    def save_snapshot(self):
        if self.last_result is None:
            messagebox.showinfo("Nothing to save", "Run a detection first.")
            return
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        path = os.path.join(config.OUTPUT_DIR, f"snapshot_{int(time.time())}.jpg")
        cv2.imwrite(path, self.last_result)
        self.status.config(text=f"Snapshot saved: {path}")
