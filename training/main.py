import matplotlib.pyplot as plt
from training.data import get_dataloaders
from training.model import build_model
from training.train import train_model
from training.evaluate import evaluate
from training.config import EPOCHS, KAGGLE_TOKEN


def plot_losses(batch_losses, val_losses):
    # Create two side-by-side graphs:
    # Left: training loss per batch (shows if model is learning during training)
    # Right: validation loss per epoch (shows if model generalizes to unseen data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(batch_losses)
    ax1.set_title("Training Loss per Batch")
    ax1.set_xlabel("Batch")
    ax1.set_ylabel("Loss")

    epochs_x = list(range(1, len(val_losses) + 1))
    ax2.plot(epochs_x, val_losses, marker='o')
    ax2.set_title("Validation Loss per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")

    plt.tight_layout()
    plt.savefig("training_report.png")
    print("Saved training_report.png")


def main():
    # Step 0: ensure Kaggle token is available before doing anything
    if not KAGGLE_TOKEN:
        raise ValueError("KAGGLE_TOKEN not set. Create a .env file with KAGGLE_TOKEN=...")

    print("--- Loading data ---")
    train_loader, val_loader, test_loader = get_dataloaders()

    print("--- Building model ---")
    model, criterion, optimizer = build_model()

    print("--- Training ---")
    batch_losses, val_losses = train_model(
        model, criterion, optimizer, train_loader, val_loader, EPOCHS
    )

    print("--- Evaluation ---")
    accuracy, loss = evaluate(model, criterion, test_loader)
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Test Loss: {loss:.4f}")

    plot_losses(batch_losses, val_losses)


if __name__ == "__main__":
    main()
