# Object Detection System using Python and OpenCV

Detects 80 object types (person, car, cell phone, bottle, chair, laptop ...) in
images, videos and live webcam using a pre-trained YOLOv4-tiny model and a Tkinter GUI.

## Quick start (VS Code)
1. Install Python 3.9 - 3.12 (tick "Add Python to PATH") and VS Code (+ Python extension).
2. VS Code -> File -> Open Folder -> `object-detection-project`.
3. Terminal -> New Terminal, then:
   ```
   python -m venv venv
   venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   python download_models.py      (skip if models/ already has 3 files)
   python main.py
   ```
4. Click **Detect Image / Detect Video / Start Webcam** in the window.

Linux only: `sudo apt install python3-tk`

## Command-line alternatives
```
python -m src.image_detection sample_data/images/street.jpg
python -m src.video_detection                      (webcam, press q to quit)
python -m src.video_detection sample_data/videos/sample.mp4
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `readNetFromDarknet` not found | You installed OpenCV 5. Run `pip install opencv-python==4.10.0.84` |
| Model file missing | Run `python download_models.py` |
| Webcam does not open | Close Zoom/Teams/Camera app; try `WEBCAM_INDEX = 1` in src/config.py; allow camera permission in Windows Settings |
| Slow / laggy video | Normal on CPU (about 8-15 FPS). Reduce `INPUT_SIZE` to (320, 320) in config.py |
| `No module named tkinter` (Linux) | `sudo apt install python3-tk` |
| `No module named cv2` | Activate the venv, then `pip install -r requirements.txt`; select that interpreter in VS Code (Ctrl+Shift+P -> Python: Select Interpreter) |
# Object-Detection-System
Real-time object detection using Python and YOLO
