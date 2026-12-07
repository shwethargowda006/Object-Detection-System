"""
config.py
---------
Central place for all settings and file paths used in the project.
Change values here instead of editing the other files.
"""
import os

# Project root folder = the folder that contains "src", "models", "outputs" ...
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- Model files (downloaded by download_models.py) ----
MODEL_DIR = os.path.join(BASE_DIR, "models")
CFG_PATH = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")          # network structure
WEIGHTS_PATH = os.path.join(MODEL_DIR, "yolov4-tiny.weights")  # trained weights
NAMES_PATH = os.path.join(MODEL_DIR, "coco.names")             # 80 class names

# ---- Output folder (processed images / videos are saved here) ----
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ---- Detection settings ----
INPUT_SIZE = (416, 416)     # image size given to the neural network
CONF_THRESHOLD = 0.40       # minimum confidence (0 to 1) to accept a detection
NMS_THRESHOLD = 0.40        # removes duplicate overlapping boxes

# ---- GUI settings ----
DISPLAY_WIDTH = 880         # size of the picture area in the window
DISPLAY_HEIGHT = 560
WEBCAM_INDEX = 0            # 0 = default laptop webcam
