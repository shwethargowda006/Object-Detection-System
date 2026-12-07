<div align="center">

# OBJECT DETECTION SYSTEM USING PYTHON AND OPENCV

A Mini Project Report submitted in partial fulfilment of the requirements for the degree of
**Bachelor of Engineering / Technology in Computer Science and Engineering**

Submitted by: **[Student Name]** (USN/Roll No: **[xxxx]**)
Under the guidance of: **[Guide Name], [Designation]**

Department of Computer Science and Engineering
**[College Name]**, [City]  |  Academic Year: [2026 - 2027]

</div>

---

## CERTIFICATE
This is to certify that the mini project entitled **"Object Detection System using Python and OpenCV"** is a bonafide work carried out by **[Student Name]** (USN: [xxxx]) in partial fulfilment of the requirements for the award of the degree of Bachelor of Engineering in Computer Science and Engineering during the academic year [2026-27]. The report has been approved as it satisfies the academic requirements of the mini project.

Guide: ____________   HOD: ____________   Principal: ____________

## ACKNOWLEDGEMENT
I express my sincere gratitude to my project guide **[Guide Name]** for continuous guidance and encouragement, to the Head of the Department of CSE, to the Principal of **[College Name]**, to all faculty members, and to my family and friends for their support during this work.

---

## TABLE OF CONTENTS
1. Abstract  2. Introduction  3. Objectives  4. Literature Survey / Existing System  5. Proposed System  6. System Requirements  7. System Design  8. Methodology  9. Implementation  10. Testing and Results  11. Advantages  12. Limitations  13. Applications  14. Conclusion  15. Future Scope  16. References

---

## 1. ABSTRACT
Object detection is a computer-vision technique that identifies *what* objects are present in an image and *where* they are located. This mini project presents a desktop **Object Detection System** developed using **Python** and **OpenCV**. The system uses the **YOLOv4-tiny** deep-learning model, pre-trained on the **COCO dataset** (80 classes), through OpenCV's DNN module. It detects common objects such as people, cars, mobile phones, bottles and chairs in three modes: still images, video files and live laptop-webcam streams. A Tkinter-based graphical interface lets users select the input, adjust the confidence threshold, view bounding boxes with class labels and confidence scores, see live object counts and save results. The system runs on an ordinary CPU without a GPU, achieving roughly 8-15 frames per second on a typical laptop, which makes it suitable for learning and for small real-time applications.

## 2. INTRODUCTION
Humans recognise objects instantly, but computers see images only as grids of numbers. Computer vision enables machines to interpret visual data. Among its tasks, *image classification* names the main object in a picture, while *object detection* finds multiple objects and draws a bounding box around each one with its class. Object detection is the base of applications such as surveillance, self-driving cars, retail analytics and assistive technology.

Earlier methods used hand-made features (Haar cascades, HOG + SVM). Modern methods use Convolutional Neural Networks (CNNs). Single-stage detectors such as **YOLO (You Only Look Once)** and **SSD** look at the whole image once and predict boxes and classes together, giving very fast detection. **OpenCV** (Open Source Computer Vision Library) provides image handling, video capture, drawing functions and a DNN module able to run pre-trained networks, which allows a student project to use state-of-the-art models without training from scratch.

## 3. OBJECTIVES
1. To study the working principle of object detection using deep learning.
2. To build a system that detects everyday objects (person, car, cell phone, bottle, chair, etc.) using a pre-trained YOLOv4-tiny model.
3. To support detection in images, recorded videos and live webcam streams.
4. To display bounding boxes, class names and confidence scores on the output.
5. To provide a simple, attractive GUI usable by non-programmers.
6. To save the processed results for later use.

## 4. EXISTING SYSTEM
* **Manual monitoring:** a human watches camera feeds or images; this is slow, tiring and error-prone.
* **Classical computer vision (Haar cascades, HOG+SVM):** works for a single object type (e.g., faces) but needs separate classifiers per object, is sensitive to lighting, pose and background, and has low accuracy for many classes.
* **Heavy deep-learning detectors (Faster R-CNN, full YOLO):** accurate but need GPUs and large memory, so they are hard to run on student laptops.
* **Cloud APIs:** need internet, may be paid, and raise privacy concerns.

## 5. PROPOSED SYSTEM
The proposed system uses a lightweight pre-trained **YOLOv4-tiny** network loaded with OpenCV's DNN module. It runs offline on a CPU, detects 80 object categories with one model, and provides a single GUI for image, video and webcam input. Detection results are drawn on the frame with coloured boxes, labels and confidence percentages, and a live count of each object type is displayed. Users can change the confidence threshold with a slider and save snapshots or processed videos.

## 6. SYSTEM REQUIREMENTS
**Hardware:** Processor Intel Core i3 / Ryzen 3 or above (i5 recommended); RAM 4 GB minimum (8 GB recommended); Free disk 500 MB; Webcam (built-in laptop camera); GPU not required.

**Software:** Windows 10/11, Ubuntu or macOS; Python 3.9 - 3.12; OpenCV 4.10 (`opencv-python`); NumPy; Pillow; Tkinter (comes with Python); VS Code as the editor.

## 7. SYSTEM DESIGN
### 7.1 Architecture
```
 +-----------+   +-------------+   +------------------+   +---------------+   +----------+
 | Input     |-->| Frame       |-->| Object Detector  |-->| Draw boxes &  |-->| GUI      |
 | Image /   |   | Reading     |   | (YOLOv4-tiny via |   | labels, count |   | display  |
 | Video /   |   | (OpenCV)    |   | OpenCV DNN)      |   | objects       |   | & save   |
 | Webcam    |   |             |   |                  |   |               |   |          |
 +-----------+   +-------------+   +------------------+   +---------------+   +----------+
```
### 7.2 Modules
| Module / File | Purpose |
|---|---|
| `main.py` | Starts the application |
| `src/config.py` | Paths and settings (thresholds, input size) |
| `src/detector.py` | Loads model, detects objects, draws boxes |
| `src/image_detection.py` | Image detection helper |
| `src/video_detection.py` | Video / webcam helper (no GUI) |
| `src/gui.py` | Tkinter interface |
| `download_models.py` | Downloads model files |

### 7.3 Flow of the system
Start -> Load model -> User chooses Image / Video / Webcam -> Read frame -> Pre-process (resize 416x416, scale 1/255, BGR->RGB) -> Forward pass through network -> Filter by confidence -> Non-Maximum Suppression -> Draw boxes -> Show on GUI / save -> Next frame or End.

## 8. METHODOLOGY
1. **Model loading:** `cv2.dnn.readNetFromDarknet()` loads the network structure (`.cfg`) and trained weights (`.weights`). Class names are read from `coco.names`.
2. **Pre-processing:** Each frame is resized to 416x416, pixel values are scaled to 0-1 and colour order is converted from BGR to RGB.
3. **Detection (YOLO):** The image is divided into a grid; every grid cell predicts bounding boxes, an objectness score and class probabilities in a single forward pass. YOLOv4-tiny uses a compact CSPDarknet backbone and two detection scales for speed.
4. **Confidence filtering:** Predictions below the confidence threshold (default 0.40) are discarded.
5. **Non-Maximum Suppression (NMS):** Overlapping boxes for the same object are removed, keeping the best one (IoU threshold 0.40).
6. **Visualisation:** `cv2.rectangle` and `cv2.putText` draw the boxes and labels.
7. **Input handling:** `cv2.imread` for images; `cv2.VideoCapture(path)` for videos; `cv2.VideoCapture(0)` for the webcam. Video frames are processed in a loop scheduled with Tkinter's `after()` so the GUI stays responsive.
8. **Output:** Annotated images are saved as JPG and processed videos as MP4 in the `outputs/` folder.

## 9. IMPLEMENTATION
Language: Python 3. Libraries: OpenCV (DNN, video I/O, drawing), NumPy (array handling), Pillow (convert OpenCV frames for Tkinter), Tkinter (GUI). The core class `ObjectDetector` has one method `detect(frame)` that returns the annotated frame and a list of detected labels; image, video, webcam and GUI code all reuse it. Complete source code is given in the project folder.

## 10. TESTING AND RESULTS
Tested on a laptop CPU (no GPU). Sample test: a football-match image gave **5 persons and 1 sports ball** detected with the ball at 94 % confidence (see `screenshots/output_image_detection.jpg`). Average processing time was about **0.1 s per frame (~9-10 FPS)** for 416x416 input.

| Test case | Input | Expected | Result |
|---|---|---|---|
| TC1 | Image with people | Boxes on persons | Pass |
| TC2 | Image without known objects | "No objects found" | Pass |
| TC3 | Video file (mp4) | Detection each frame, output saved | Pass |
| TC4 | Webcam | Live detection with FPS | Pass |
| TC5 | Invalid / corrupt image | Error message | Pass |
| TC6 | Missing model files | Error dialog asking to run downloader | Pass |
| TC7 | Slider changed to 70 % | Fewer, more certain detections | Pass |

## 11. ADVANTAGES
* Works offline; no internet or paid API needed after setup.
* Runs on a normal CPU; no GPU required.
* One model detects 80 categories.
* Simple GUI; supports image, video and webcam.
* Modular, beginner-friendly code that is easy to extend.
* Free and open-source tools only.

## 12. LIMITATIONS
* Accuracy is lower than larger models (tiny model trades accuracy for speed).
* Small, distant or heavily hidden objects may be missed.
* Only the 80 COCO classes are recognised.
* Speed depends on the CPU; large videos process slowly.

## 13. APPLICATIONS
Surveillance and security; traffic monitoring and vehicle counting; smart retail (shelf and customer analytics); autonomous vehicles and robotics; assistive technology for visually impaired users; industrial inspection; smart homes; attendance/crowd counting; education and research.

## 14. CONCLUSION
The project successfully implements a real-time object detection system with Python and OpenCV. It detects multiple everyday objects in images, videos and webcam streams with acceptable speed on an ordinary laptop. The project gave practical experience with deep-learning inference, OpenCV, GUI development and modular programming, and shows that powerful computer-vision applications can be built with free tools and pre-trained models.

## 15. FUTURE SCOPE
* Train a custom model on a user dataset (e.g., helmets, specific products).
* Add object tracking (e.g., SORT / DeepSORT) and counting across lines.
* Use GPU / larger YOLO models for higher accuracy; try YOLOv8 with ONNX.
* Voice alerts for detected objects; send e-mail/SMS alerts for intruders.
* Web or mobile app version; IP / CCTV camera and Raspberry Pi support.
* Store detection logs in a database with analytics dashboard.

## 16. REFERENCES
1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR, 2016.
2. A. Bochkovskiy, C.-Y. Wang, H.-Y. M. Liao, "YOLOv4: Optimal Speed and Accuracy of Object Detection," arXiv:2004.10934, 2020.
3. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV, 2014.
4. OpenCV documentation - https://docs.opencv.org
5. Darknet / YOLOv4 repository - https://github.com/AlexeyAB/darknet
6. Python documentation - https://docs.python.org
