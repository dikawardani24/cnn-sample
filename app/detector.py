"""
Object detection module using YOLOv8.

Provides the `detect` function that runs inference on an image and returns
cat/dog detections with bounding boxes.

Model weight path is configurable via `MODELS_DIR` in `.env`.
"""

import os
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()
MODELS_DIR = os.getenv("MODELS_DIR", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "yolov8m.pt")
model = YOLO(MODEL_PATH)


def detect(image):
    """Run YOLOv8 inference and filter for cat/dog detections.

    Args:
        image: PIL Image or numpy array.

    Returns:
        tuple: (list of dicts with "label" and "confidence",
                numpy array with bounding boxes drawn)
    """
    results = model(image)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = results[0].names[cls_id]
        if label in ("cat", "dog"):
            detections.append({"label": label, "confidence": conf})
    annotated = results[0].plot()
    return detections, annotated
