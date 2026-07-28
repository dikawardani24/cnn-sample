import os
import matplotlib.pyplot as plt
import torch

from cnn.data import get_dataloaders
from cnn.model import build_model, load_pretrained_model
from cnn.train import train_model
from cnn.evaluate import full_evaluation, print_metrics
from cnn.calibrate import calibrate_temperature
from cnn.config import (
    CLASS_NAMES, DEVICE, EPOCHS_PHASE1, EPOCHS_PHASE2, KAGGLE_TOKEN,
)

MODELS_DIR = os.getenv("MODELS_DIR", "models")


def plot_training(batch_losses, val_losses):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(batch_losses)
    ax1.set_title("Training Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    epochs_x = list(range(1, len(val_losses) + 1))
    ax2.plot(epochs_x, val_losses, marker="o")
    ax2.set_title("Validation Loss per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    plt.tight_layout()
    plt.savefig("training_report.png")
    print("Saved training_report.png")


def test_ood_examples(model, temperature, threshold):
    from cnn.inference import Classifier
    clf = Classifier(model, temperature=temperature, unknown_threshold=threshold)
    test_paths = [
        "/Users/intikom/Desktop/Screenshot 2026-07-21 at 11.18.03.png",
    ]
    print("\n--- OOD Test Samples ---")
    for path in test_paths:
        if os.path.isfile(path):
            label, conf, probs = clf.predict(path)
            prob_str = ", ".join(f"{CLASS_NAMES[i]}: {p*100:.1f}%" for i, p in enumerate(probs))
            print(f"  {os.path.basename(path):40s} \u2192 {label:8s} (conf={conf*100:.1f}%) [{prob_str}]")


def main():
    if not KAGGLE_TOKEN:
        raise ValueError("KAGGLE_TOKEN not set. Create a .env file with KAGGLE_TOKEN=...")

    print("--- Loading data ---")
    train_loader, val_loader, test_loader = get_dataloaders()

    old_ckpt = os.path.join(MODELS_DIR, "best_model.pth")
    if os.path.isfile(old_ckpt):
        print(f"\n--- Loading pretrained weights from {old_ckpt} ---")
        model, criterion, optim_sched1, optim_sched2 = load_pretrained_model(old_ckpt)
    else:
        print("\n--- Building model from ImageNet weights ---")
        model, criterion, optim_sched1, optim_sched2 = build_model()

    print(f"Device: {DEVICE}")
    print(f"Classes: {CLASS_NAMES}")

    print("\n--- Training ---")
    batch_losses, val_losses = train_model(
        model, criterion, optim_sched1, optim_sched2,
        train_loader, val_loader,
        EPOCHS_PHASE1, EPOCHS_PHASE2,
    )

    print("\n--- Temperature Calibration ---")
    temperature = calibrate_temperature(model, val_loader)

    print("\n--- Evaluation (without unknown threshold) ---")
    results = full_evaluation(model, test_loader, temperature=temperature, unknown_threshold=0.0)
    print_metrics(results)

    print("\n--- Evaluation (with unknown threshold) ---")
    threshold = 0.6
    results_thresh = full_evaluation(model, test_loader, temperature=temperature, unknown_threshold=threshold)
    print_metrics(results_thresh)

    test_ood_examples(model, temperature, threshold)

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "temperature.txt"), "w") as f:
        f.write(str(temperature))
    with open(os.path.join(MODELS_DIR, "threshold.txt"), "w") as f:
        f.write(str(threshold))

    plot_training(batch_losses, val_losses)


if __name__ == "__main__":
    main()
