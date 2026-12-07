"""
download_models.py
------------------
Downloads the pre-trained YOLOv4-tiny model files into the "models" folder.
Run once:   python download_models.py
"""
import os
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

FILES = {
    "yolov4-tiny.cfg":
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
    "coco.names":
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names",
    "yolov4-tiny.weights":
        "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
}


def show_progress(block, block_size, total):
    if total > 0:
        percent = min(100, block * block_size * 100 // total)
        print(f"\r   {percent}%", end="", flush=True)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            print(f"[skip] {name} already exists")
            continue
        print(f"[download] {name}")
        try:
            urllib.request.urlretrieve(url, path, show_progress)
            print("\n   done")
        except Exception as err:
            print(f"\n   FAILED: {err}\n   Download manually from: {url}\n"
                  f"   and save it as: {path}")


if __name__ == "__main__":
    main()
