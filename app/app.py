import gradio as gr
from PIL import Image
from app.detector import detect


def predict(image):
    detections, annotated = detect(image)
    result = Image.fromarray(annotated)
    if not detections:
        return result, "No cat or dog detected"
    labels = [f"{d['label']} ({d['confidence']*100:.1f}%)" for d in detections]
    return result, ", ".join(labels)


iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[gr.Image(type="pil"), "text"],
    title="Cat & Dog Detector",
    description="Upload an image — detects cats and dogs with bounding boxes.",
)

if __name__ == "__main__":
    iface.launch()
