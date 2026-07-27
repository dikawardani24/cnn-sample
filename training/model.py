import torch.nn as nn
import torch
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from training.config import DEVICE, LR


def build_model():
    # Load MobileNetV2 pretrained on ImageNet (1.2M images, 1000 classes)
    # This is "transfer learning": the model already knows low-level features
    # like edges, shapes, and textures — we only need to retrain the final
    # classifier to distinguish cats vs dogs instead of 1000 categories
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)

    # Freeze all feature extraction layers (the convolutional backbone)
    # "requires_grad = False" means these weights won't be updated during training
    # This saves time and prevents overfitting on a small dataset
    for p in model.features.parameters():
        p.requires_grad = False

    # Replace the original classifier (1000 classes) with a binary classifier
    # nn.Sequential chains layers: Dropout → Linear
    # Dropout(0.2): randomly disables 20% of neurons to prevent overfitting
    # Linear(last_channel, 1): outputs a single number (logit)
    #   Positive logit → Dog, Negative logit → Cat
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, 1),
    )

    # Move model to GPU (if available) or keep on CPU
    model = model.to(DEVICE)

    # BCEWithLogitsLoss combines a Sigmoid layer + Binary Cross-Entropy loss
    # This is the standard loss function for binary classification
    # It measures how wrong the prediction is compared to the true label
    criterion = nn.BCEWithLogitsLoss()

    # Adam optimizer: adapts learning rate per parameter
    # More effective than basic SGD for most cases
    # We only pass classifier parameters (frozen backbone won't update)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

    return model, criterion, optimizer
