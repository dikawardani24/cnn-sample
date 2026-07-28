import torch
import torch.nn.functional as F
import numpy as np
from cnn.config import CLASS_NAMES, DEVICE


@torch.no_grad()
def full_evaluation(model, loader, temperature=1.0, unknown_threshold=0.0):
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x) / temperature
        loss = criterion(logits, y.long())
        total_loss += loss.item()

        probs = F.softmax(logits, dim=1)
        max_probs, preds = probs.max(dim=1)

        if unknown_threshold > 0:
            preds[max_probs < unknown_threshold] = len(CLASS_NAMES)

        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())
        all_probs.append(probs.cpu())

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = torch.cat(all_probs).numpy()
    avg_loss = total_loss / len(loader)

    return compute_classification_metrics(targets, preds, probs, avg_loss)


def compute_classification_metrics(targets, preds, probs, avg_loss):
    num_classes = len(CLASS_NAMES)
    extra_class = preds.max() >= num_classes
    n_classes = num_classes + (1 if extra_class else 0)

    conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(targets, preds):
        conf_matrix[t, p] += 1

    metrics = {}
    for c in range(num_classes):
        tp = conf_matrix[c, c]
        fp = conf_matrix[:, c].sum() - tp
        fn = conf_matrix[c, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = conf_matrix[c, :].sum()
        metrics[CLASS_NAMES[c]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        }

    if extra_class:
        c = num_classes
        tp = conf_matrix[c, c]
        fp = conf_matrix[:, c].sum() - tp
        fn = conf_matrix[c, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        metrics["Unknown"] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(conf_matrix[c, :].sum()),
        }

    correct = conf_matrix.diagonal().sum()
    total = conf_matrix.sum()
    overall_acc = correct / total if total > 0 else 0.0

    return {
        "accuracy": overall_acc,
        "loss": avg_loss,
        "confusion_matrix": conf_matrix,
        "per_class": metrics,
    }


def print_metrics(results):
    print(f"\n{'='*60}")
    print(f"Test Loss:     {results['loss']:.4f}")
    print(f"Test Accuracy: {results['accuracy']*100:.2f}%")
    print(f"{'='*60}")
    print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
    print(f"{'-'*58}")
    for cls_name, m in results["per_class"].items():
        print(f"{cls_name:<12} {m['precision']*100:<12.2f} {m['recall']*100:<12.2f} {m['f1']*100:<12.2f} {m['support']:<10}")
    print(f"{'='*60}")
    print("Confusion Matrix:")
    print(results["confusion_matrix"])
    print(f"{'='*60}")
