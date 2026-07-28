import os
import torch
import torch.nn as nn
import torch.nn.init as init
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from cnn.config import DEVICE, LR_PHASE1, LR_PHASE2, NUM_CLASSES, WEIGHT_DECAY


def _make_classifier(in_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )


def _build_optimizers(model):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer_phase1 = torch.optim.AdamW(
        model.classifier.parameters(), lr=LR_PHASE1, weight_decay=WEIGHT_DECAY,
    )
    scheduler_phase1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_phase1, T_max=10, eta_min=1e-6,
    )

    for name, param in model.features.named_parameters():
        if "features" in name:
            parts = name.split(".")
            if len(parts) >= 2 and parts[0] == "features":
                layer_idx = int(parts[1])
                param.requires_grad = layer_idx >= 14

    params_phase2 = [p for n, p in model.features.named_parameters() if p.requires_grad]
    params_phase2.extend(list(model.classifier.parameters()))
    optimizer_phase2 = torch.optim.AdamW(
        params_phase2, lr=LR_PHASE2, weight_decay=WEIGHT_DECAY,
    )
    scheduler_phase2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_phase2, T_max=15, eta_min=1e-7,
    )

    return criterion, (optimizer_phase1, scheduler_phase1), (optimizer_phase2, scheduler_phase2)


def build_model():
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    for p in model.features.parameters():
        p.requires_grad = False
    model.classifier = _make_classifier(model.last_channel, NUM_CLASSES)
    model = model.to(DEVICE)
    criterion, opt1, opt2 = _build_optimizers(model)
    return model, criterion, opt1, opt2


def load_pretrained_model(old_checkpoint_path):
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    old_state = torch.load(old_checkpoint_path, map_location="cpu")

    for p in model.features.parameters():
        p.requires_grad = False

    old_has_3_outputs = False
    for key in old_state:
        w = old_state[key]
        if "classifier" in key and "weight" in key and w.dim() == 2 and w.shape[0] == 3:
            old_has_3_outputs = True
            break

    if old_has_3_outputs:
        print("Old checkpoint already has 3 output classes. Loading directly.")
        model.classifier = _make_classifier(model.last_channel, 3)
        model.load_state_dict(old_state, strict=False)
    else:
        is_binary = any(
            "classifier" in key and "weight" in key
            and old_state[key].dim() == 2 and old_state[key].shape[0] == 1
            for key in old_state
        )

        if is_binary:
            print("Old checkpoint is binary (1 output). Transferring to 3-class classifier.")
            old_weight = old_state["classifier.1.weight"]
            old_bias = old_state["classifier.1.bias"]

            new_classifier = _make_classifier(model.last_channel, 3)
            model.classifier = new_classifier
            new_linear = model.classifier[5]

            with torch.no_grad():
                new_linear.weight[0] = old_weight.squeeze(0)  # Cat logit
                new_linear.weight[1] = old_weight.squeeze(0)  # Dog logit
                new_linear.bias[0] = old_bias.squeeze(0)
                new_linear.bias[1] = old_bias.squeeze(0)
                init.kaiming_normal_(new_linear.weight[2].unsqueeze(0), mode="fan_out", nonlinearity="relu")
                new_linear.bias[2] = 0.0

            features_only = {k: v for k, v in old_state.items() if k.startswith("features.")}
            model.load_state_dict(features_only, strict=False)
            print("Old binary weights transferred. 'Other' class initialized with Kaiming normal.")
        else:
            print("Old checkpoint unrecognized. Building from ImageNet weights.")
            model.classifier = _make_classifier(model.last_channel, 3)

    model = model.to(DEVICE)
    criterion, opt1, opt2 = _build_optimizers(model)
    return model, criterion, opt1, opt2
