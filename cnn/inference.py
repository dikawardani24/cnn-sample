import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from cnn.config import CLASS_NAMES, DEVICE, IMG_SIZE


def build_inference_transform():
    return transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.Lambda(lambda x: x.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class Classifier:
    def __init__(self, model, temperature=1.0, unknown_threshold=0.6):
        self.model = model
        self.model.eval()
        self.transform = build_inference_transform()
        self.temperature = temperature
        self.unknown_threshold = unknown_threshold

    @torch.no_grad()
    def predict(self, image):
        if isinstance(image, str):
            image = Image.open(image)
        if not isinstance(image, torch.Tensor):
            image = self.transform(image).unsqueeze(0).to(DEVICE)

        logits = self.model(image)
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=1).squeeze(0)
        max_prob, pred_idx = probs.max(dim=0)
        max_prob = max_prob.item()
        pred_idx = pred_idx.item()

        if max_prob < self.unknown_threshold:
            return "Unknown", max_prob, probs.cpu().tolist()

        label = CLASS_NAMES[pred_idx]
        return label, max_prob, probs.cpu().tolist()

    @torch.no_grad()
    def predict_batch(self, images):
        tensors = []
        for img in images:
            if isinstance(img, str):
                img = Image.open(img)
            tensors.append(self.transform(img))
        batch = torch.stack(tensors).to(DEVICE)
        logits = self.model(batch)
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=1)

        max_probs, pred_idxs = probs.max(dim=1)
        results = []
        for i in range(len(images)):
            mp = max_probs[i].item()
            pi = pred_idxs[i].item()
            if mp < self.unknown_threshold:
                results.append(("Unknown", mp, probs[i].cpu().tolist()))
            else:
                results.append((CLASS_NAMES[pi], mp, probs[i].cpu().tolist()))
        return results
