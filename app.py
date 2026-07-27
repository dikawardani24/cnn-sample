import torch
import torch.nn as nn
import gradio as gr
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision import transforms
from PIL import Image

from config import DEVICE, IMG_SIZE


def load_model():
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, 1),
    )
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


def predict(image):
    img = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logit = model(img)
        prob = torch.sigmoid(logit).item()
    if prob > 0.5:
        return f"Dog ({prob*100:.1f}%)"
    else:
        return f"Cat ({(1-prob)*100:.1f}%)"


iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Cat vs Dog Classifier",
    description="Upload an image of a cat or dog to classify it.",
)

if __name__ == "__main__":
    iface.launch()
