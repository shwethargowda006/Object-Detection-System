"""
detector.py
-----------
Object detection module.
Loads the pre-trained YOLOv4-tiny model (trained on the COCO dataset, 80 classes
such as person, car, bottle, chair, cell phone ...) and detects objects in a frame
using OpenCV's DNN module.
"""
import os
import cv2
import numpy as np
from src import config


class ObjectDetector:
    def __init__(self, conf_threshold=config.CONF_THRESHOLD,
                 nms_threshold=config.NMS_THRESHOLD):
        # 1. Make sure model files exist
        for path in (config.CFG_PATH, config.WEIGHTS_PATH, config.NAMES_PATH):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model file missing: {path}\n"
                    "Run  python download_models.py  first.")

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        # 2. Read class names (one name per line)
        with open(config.NAMES_PATH, "r") as f:
            self.class_names = [line.strip() for line in f if line.strip()]

        # 3. Load the network and wrap it in OpenCV's DetectionModel
        net = cv2.dnn.readNetFromDarknet(config.CFG_PATH, config.WEIGHTS_PATH)
        self.model = cv2.dnn_DetectionModel(net)
        self.model.setInputParams(size=config.INPUT_SIZE,
                                  scale=1 / 255.0,   # pixel values -> 0..1
                                  swapRB=True)       # OpenCV is BGR, model wants RGB

        # 4. A fixed random colour for every class (same seed = same colours)
        rng = np.random.RandomState(42)
        self.colors = rng.randint(50, 255, size=(len(self.class_names), 3)).tolist()

    def detect(self, frame):
        """
        Detect objects in one frame (a NumPy image in BGR format).
        Returns:
            output_frame : copy of the frame with boxes and labels drawn
            labels       : list of detected class names, e.g. ['person', 'car']
        """
        output = frame.copy()
        class_ids, scores, boxes = self.model.detect(
            frame, self.conf_threshold, self.nms_threshold)

        labels = []
        if len(class_ids) == 0:          # nothing detected
            return output, labels

        for class_id, score, box in zip(np.array(class_ids).flatten(),
                                        np.array(scores).flatten(), boxes):
            x, y, w, h = [int(v) for v in box]
            name = self.class_names[int(class_id)]
            color = self.colors[int(class_id)]
            labels.append(name)

            # draw the bounding box
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

            # draw label text with a filled background so it is readable
            text = f"{name} {score * 100:.0f}%"
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            top = max(y - th - base - 4, 0)
            cv2.rectangle(output, (x, top), (x + tw + 6, top + th + base + 4), color, -1)
            cv2.putText(output, text, (x + 3, top + th + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        return output, labels
