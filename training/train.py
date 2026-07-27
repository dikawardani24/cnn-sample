import os
import torch
from training.config import DEVICE


def train_one_epoch(model, criterion, optimizer, loader, epoch, total_epochs, batch_losses=None):
    # Set model to training mode
    # This enables dropout and batch norm behavior specific to training
    model.train()

    total_batches = len(loader)
    # Loop over every batch of images in the training set
    for batch_idx, (x, y) in enumerate(loader):
        # Move images (x) and labels (y) to GPU/CPU
        # .unsqueeze(1) changes shape from [32] to [32,1] so it matches
        # the model output shape [32,1] — needed for loss calculation
        x, y = x.to(DEVICE), y.float().unsqueeze(1).to(DEVICE)

        # Reset gradients from previous batch
        # Gradients accumulate by default; if we don't zero them,
        # we'd be mixing gradients across batches
        optimizer.zero_grad()

        # Forward pass: feed images through the model to get predictions
        out = model(x)

        # Calculate loss: how far are predictions from true labels?
        loss = criterion(out, y)

        # Backward pass: compute gradients (derivatives) for each weight
        # These gradients tell us how to adjust weights to reduce loss
        loss.backward()

        # Update weights using the gradients and optimizer (Adam)
        # This is the actual "learning" step
        optimizer.step()

        print(f"  Batch {batch_idx+1}/{total_batches} — Loss: {loss.item():.4f}")

        # Store loss for plotting later
        if batch_losses is not None:
            batch_losses.append(loss.item())


@torch.no_grad()
def validate(model, criterion, loader):
    # Set model to evaluation mode
    # Disables dropout and uses running averages for batch norm
    model.eval()

    # @torch.no_grad() disables gradient computation
    # During validation we don't need gradients (no weight updates)
    # This saves memory and speeds up computation significantly
    running = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.float().unsqueeze(1).to(DEVICE)
        out = model(x)
        # Accumulate loss for all batches
        running += criterion(out, y).item()

    # Return average loss across all validation batches
    return running / len(loader)


def train_model(model, criterion, optimizer, train_loader, val_loader, epochs):
    # Store loss values for plotting the training graph
    batch_losses = []
    val_losses = []

    # Track the best validation loss so we can save the best model
    best_val_loss = float('inf')

    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")

        # Train on all training batches for one epoch
        train_one_epoch(model, criterion, optimizer, train_loader,
                        epoch, epochs, batch_losses)

        # After training, evaluate on validation set to check improvement
        val_loss = validate(model, criterion, val_loader)
        val_losses.append(val_loss)
        print(f"  >>> Val Loss: {val_loss:.4f}")

        # If validation loss improved, save the model weights to disk
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            models_dir = os.getenv("MODELS_DIR", "models")
            torch.save(model.state_dict(), os.path.join(models_dir, "best_model.pth"))
            print(f"  >>> Saved best_model.pth (val_loss: {val_loss:.4f})")

    return batch_losses, val_losses
