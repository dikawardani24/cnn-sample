import torch
from training.config import DEVICE


@torch.no_grad()
def evaluate(model, criterion, loader):
    # Set to evaluation mode (disables dropout, uses running stats)
    model.eval()

    correct = 0
    total = 0
    running = 0.0

    for x, y in loader:
        x, y = x.to(DEVICE), y.float().unsqueeze(1).to(DEVICE)

        # Forward pass: get raw logits for each image
        out = model(x)

        # Accumulate loss (for reporting)
        running += criterion(out, y).item()

        # Convert logit to probability using sigmoid
        # sigmoid(x) squashes output to 0.0–1.0
        # > 0.5 → Dog (1), < 0.5 → Cat (0)
        pred = (torch.sigmoid(out) > 0.5).float()

        # Count how many predictions match the true label
        correct += (pred.eq(y)).sum().item()
        total += y.size(0)

    # Accuracy: percentage of correct predictions
    accuracy = 100 * correct / total

    # Average loss across all test batches
    loss = running / len(loader)

    return accuracy, loss
