import gradio as gr
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision import transforms

from yolo.detector import detect
from cnn.config import DEVICE, IMG_SIZE

classifier = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
for p in classifier.features.parameters():
    p.requires_grad = False
classifier.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(classifier.last_channel, 1),
)
classifier.load_state_dict(torch.load("models/best_model.pth", map_location=DEVICE))
classifier = classifier.to(DEVICE)
classifier.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Lambda(lambda x: x.convert("RGB")),
    transforms.ToTensor(),
])


CONFIDENCE_THRESHOLD = 0.85


def classify(image):
    img = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logit = classifier(img)
        prob = torch.sigmoid(logit).item()
    confidence = max(prob, 1 - prob)
    print(f'prob: {prob}, confidence: {confidence}')
    if confidence < CONFIDENCE_THRESHOLD:
        return "Neither cat nor dog"
    if prob > 0.5:
        return f"Dog ({prob*100:.1f}%)"
    return f"Cat ({(1-prob)*100:.1f}%)"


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
        gr.Markdown("Classifies the whole image as **Cat** or **Dog** using MobileNetV2.")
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
