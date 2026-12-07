# PPT Content - Object Detection System using Python and OpenCV
(Suggested: dark blue/white theme, 1 key image per slide, max 5-6 bullets, 14 slides, ~10 min talk)

### Slide 1 - Title
Object Detection System using Python and OpenCV | Name, USN, Guide, Department of CSE, College, Year
*Say:* "Good morning. I will present a system that finds and labels objects in images, videos and live webcam."

### Slide 2 - Introduction
* Object detection = find WHAT objects are in an image and WHERE
* Used in security, traffic, self-driving cars, retail
* Deep learning (CNN) made it fast and accurate
* Image: classification vs detection comparison

### Slide 3 - Problem Statement
Manual monitoring is slow and error-prone; classical methods detect only one type of object; heavy models need GPUs. We need a light, offline, easy-to-use detector.

### Slide 4 - Objectives
* Detect person, car, phone, bottle, chair and more  * Support image, video, webcam  * Show boxes + confidence  * Simple GUI  * Save results

### Slide 5 - Existing vs Proposed System
Two-column table: Existing (manual, Haar/HOG, heavy GPU models, paid cloud APIs) vs Proposed (YOLOv4-tiny, CPU only, offline, 80 classes, GUI).

### Slide 6 - System Architecture
Diagram: Input -> Frame reading -> Pre-processing -> YOLOv4-tiny (OpenCV DNN) -> NMS -> Draw boxes -> GUI / Save

### Slide 7 - Technologies Used
Python 3 | OpenCV 4.10 | NumPy | Pillow | Tkinter | VS Code | COCO dataset | YOLOv4-tiny

### Slide 8 - How YOLO Works
Image divided in grid -> each cell predicts boxes + class -> remove low confidence -> NMS removes duplicates. "You Only Look Once" = single pass = fast.

### Slide 9 - Project Modules
detector.py (core) | image_detection.py | video_detection.py | gui.py | config.py | download_models.py | main.py

### Slide 10 - Implementation Highlights
Show 6-8 lines of `detector.py` (model loading + `model.detect()`), and the `root.after()` video loop.

### Slide 11 - Output Screenshots
Insert: `screenshots/gui_preview.png`, `screenshots/output_image_detection.jpg`, plus your own webcam and video screenshots.

### Slide 12 - Results and Testing
~9-10 FPS on CPU; 80 classes; test-case table (image, video, webcam, errors) - all pass.

### Slide 13 - Advantages, Limitations, Applications
Advantages: offline, free, no GPU, simple. Limitations: tiny model misses small objects; fixed 80 classes. Applications: surveillance, traffic, retail, assistive tech.

### Slide 14 - Conclusion and Future Scope
Conclusion: working real-time detector built with free tools. Future: custom training, tracking, alerts, mobile/web app, YOLOv8. Final slide: "Thank you - Questions?"

## Live demo order (2 min)
1. `python main.py`  2. Detect Image  3. Detect Video  4. Start Webcam (hold up phone, bottle) 5. Move confidence slider.

## Likely viva questions
* What is YOLO? Why "tiny"? * What is the COCO dataset? * What is NMS? * What is confidence threshold? * Why OpenCV 4 not 5? (Darknet support removed in 5) * Why BGR->RGB? * What is `cv2.VideoCapture(0)`? * How can accuracy be improved? * Difference between classification and detection?
