
import cv2
import numpy as np
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, conf_threshold=0.50,
                 nms_threshold=0.45):

        # Load YOLOv8 small model
        self.model = YOLO("yolov8s.pt")

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        self.class_names = self.model.names

        rng = np.random.RandomState(42)
        self.colors = rng.randint(
            50, 255,
            size=(len(self.class_names), 3)
        ).tolist()

    def detect(self, frame):

        output = frame.copy()

        results = self.model.predict(
            source=frame,
            imgsz=640,
            conf=self.conf_threshold,
            iou=self.nms_threshold,
            device="cpu",
            verbose=False
        )

        labels = []

        for box in results[0].boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            name = self.class_names[class_id]
            color = self.colors[class_id]

            labels.append(name)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            text = f"{name} {confidence * 100:.1f}%"

            cv2.putText(
                output,
                text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return output, labels
