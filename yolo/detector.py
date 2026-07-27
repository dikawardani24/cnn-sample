"""
Object detection module using YOLO.

Provides the `detect` function that runs inference on an image and returns
cat/dog detections with bounding boxes.

Model and threshold are configurable via `.env`:
  - MODELS_DIR: directory for model weights (default: models)
  - MODEL_NAME: YOLO model filename (default: yolov8m.pt)
  - CONF_THRESHOLD: detection confidence threshold (default: 0.1)
"""

import os
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()
MODELS_DIR = os.getenv("MODELS_DIR", "models")
MODEL_NAME = os.getenv("MODEL_NAME", "yolo11x.pt")
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_NAME)
model = YOLO(MODEL_PATH)


CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.05"))


def detect(image, conf=CONF_THRESHOLD):
    """Run YOLO inference and filter for cat/dog detections.

    Args:
        image: PIL Image or numpy array.
        conf: Confidence threshold (default 0.05).

    Returns:
        tuple: (list of dicts with "label" and "confidence",
                numpy array with bounding boxes drawn)
    """
    results = model(image, conf=conf)
    detections = []
    all_found = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = results[0].names[cls_id]
        all_found.append(f"{label}({conf:.2f})")
        if label in ("cat", "dog"):
            detections.append({"label": label, "confidence": conf})
    annotated = results[0].plot()
    print("ALL detections:", ", ".join(all_found))
    return detections, annotated
