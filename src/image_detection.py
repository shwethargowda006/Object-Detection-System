"""
image_detection.py
------------------
Helper for detecting objects in a single image file.
Can also be run directly:  python -m src.image_detection path/to/image.jpg
"""
import os
import sys
import cv2
from src import config
from src.detector import ObjectDetector


def detect_image(detector, image_path, save=True):
    """Read an image, run detection and (optionally) save the result."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    result, labels = detector.detect(image)

    saved_path = None
    if save:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        name = os.path.splitext(os.path.basename(image_path))[0]
        saved_path = os.path.join(config.OUTPUT_DIR, f"{name}_detected.jpg")
        cv2.imwrite(saved_path, result)
    return result, labels, saved_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.image_detection <image_path>")
        sys.exit(1)
    det = ObjectDetector()
    img, found, path = detect_image(det, sys.argv[1])
    print("Objects found:", found)
    print("Saved to:", path)
    cv2.imshow("Result (press any key)", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
