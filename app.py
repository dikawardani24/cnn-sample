import os
import torch
import torch.nn as nn
import gradio as gr
from PIL import Image
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from cnn.config import CLASS_NAMES, DEVICE, NUM_CLASSES
from cnn.inference import Classifier
from yolo.detector import detect

MODELS_DIR = os.getenv("MODELS_DIR", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
TEMP_PATH = os.path.join(MODELS_DIR, "temperature.txt")
THRESH_PATH = os.path.join(MODELS_DIR, "threshold.txt")

model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
for p in model.features.parameters():
    p.requires_grad = False
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.last_channel, 512),
    nn.ReLU(inplace=True),
    nn.BatchNorm1d(512),
    nn.Dropout(0.3),
    nn.Linear(512, NUM_CLASSES),
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

temperature = 1.0
if os.path.isfile(TEMP_PATH):
    with open(TEMP_PATH) as f:
        temperature = float(f.read().strip())

unknown_threshold = 0.6
if os.path.isfile(THRESH_PATH):
    with open(THRESH_PATH) as f:
        unknown_threshold = float(f.read().strip())

clf = Classifier(model, temperature=temperature, unknown_threshold=unknown_threshold)


def classify(image):
    label, conf, probs = clf.predict(image)
    if label == "Unknown":
        return f"Unknown (best guess: {CLASS_NAMES[probs.index(max(probs))]}, but only {conf*100:.1f}% confident)"
    return f"{label} ({conf*100:.1f}%)"


def detect_ui(image):
    detections, annotated = detect(image)
    result = Image.fromarray(annotated)
    if not detections:
        return result, "No cat or dog detected"
    labels = [f"{d['label']} ({d['confidence']*100:.1f}%)" for d in detections]
    return result, ", ".join(labels)


with gr.Blocks(title="Cat & Dog — CNN + YOLO") as iface:
    gr.Markdown("# Cat & Dog Classifier / Detector")

    with gr.Tab("CNN Classifier"):
        gr.Markdown("Classifies the whole image as **Cat**, **Dog**, or **Unknown** using MobileNetV2.")
        cnn_input = gr.Image(type="pil")
        cnn_output = gr.Textbox(label="Result")
        cnn_btn = gr.Button("Classify")
        cnn_btn.click(fn=classify, inputs=cnn_input, outputs=cnn_output)

    with gr.Tab("YOLO Detector"):
        gr.Markdown("Detects multiple **Cats** and **Dogs** with bounding boxes using YOLO.")
        yolo_input = gr.Image(type="pil")
        yolo_output = [gr.Image(type="pil"), gr.Textbox(label="Detections")]
        yolo_btn = gr.Button("Detect")
        yolo_btn.click(fn=detect_ui, inputs=yolo_input, outputs=yolo_output)

if __name__ == "__main__":
    iface.launch()
