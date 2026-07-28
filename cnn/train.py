import os
import torch
import torch.nn.functional as F
from cnn.config import DEVICE, CLASS_NAMES


@torch.no_grad()
def compute_metrics(logits, targets, num_classes):
    preds = logits.argmax(dim=1)
    per_class = {"correct": torch.zeros(num_classes), "total": torch.zeros(num_classes)}
    for c in range(num_classes):
        mask = targets == c
        per_class["total"][c] = mask.sum()
        per_class["correct"][c] = (preds[mask] == c).sum()
    acc_per_class = {}
    for c in range(num_classes):
        t = per_class["total"][c].item()
        if t > 0:
            acc_per_class[CLASS_NAMES[c]] = per_class["correct"][c].item() / t
        else:
            acc_per_class[CLASS_NAMES[c]] = 0.0
    overall_acc = (preds == targets).float().mean().item()
    return overall_acc, acc_per_class


def train_one_epoch(model, criterion, optimizer, loader, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    total_batches = len(loader)

    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        y = y.long()

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % max(1, total_batches // 5) == 0:
            print(f"  Batch {batch_idx+1}/{total_batches} — Loss: {loss.item():.4f}")

    return total_loss / total_batches


@torch.no_grad()
def validate(model, criterion, loader):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y.long())
        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_targets.append(y.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    overall_acc, acc_per_class = compute_metrics(logits, targets, NUM_CLASSES := 3)

    return total_loss / len(loader), overall_acc, acc_per_class


def train_model(model, criterion, optim_sched_pair1, optim_sched_pair2, train_loader, val_loader, epochs1, epochs2):
    batch_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None
    patience = 5
    epochs_no_improve = 0

    models_dir = os.getenv("MODELS_DIR", "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, "best_model.pth")

    for phase_name, (optimizer, scheduler), epochs in [
        ("Phase 1 (classifier head)", optim_sched_pair1, epochs1),
        ("Phase 2 (fine-tune top layers)", optim_sched_pair2, epochs2),
    ]:
        print(f"\n========== {phase_name} ==========")
        for epoch in range(epochs):
            print(f"\n--- Epoch {epoch+1}/{epochs} ---")
            train_loss = train_one_epoch(model, criterion, optimizer, train_loader, epoch, epochs)
            val_loss, val_acc, val_per_class = validate(model, criterion, val_loader)
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]

            batch_losses.append(train_loss)
            val_losses.append(val_loss)

            acc_str = " | ".join(
                f"{k}: {v*100:.1f}%" for k, v in val_per_class.items()
            )
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"  Val Acc: {val_acc*100:.2f}% ({acc_str})")
            print(f"  LR: {current_lr:.2e}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()
                torch.save(best_state, save_path)
                print(f"  >>> Saved best_model.pth (val_loss: {val_loss:.4f})")
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"  Early stopping after {epochs_no_improve} epochs without improvement")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\nLoaded best model (val_loss: {best_val_loss:.4f})")

    return batch_losses, val_losses
