# Cats vs Dogs — PyTorch Project

Classify and detect cats and dogs using CNN (MobileNetV2) and YOLO.
The CNN classifier now supports three classes: **Cat**, **Dog**, and **Other** (non-animal images), with confidence-based rejection.

## Directory Structure

```
├── cnn/                  # CNN classifier (training, calibration, inference)
│   ├── config.py         # Hyperparameters & settings
│   ├── data.py           # Dataset download, augmentation, DataLoaders
│   ├── model.py          # Model builder + old checkpoint loader
│   ├── train.py          # Training & validation loop
│   ├── evaluate.py       # Confusion matrix, precision, recall, F1
│   ├── calibrate.py      # Post-hoc temperature scaling
│   ├── inference.py      # Prediction pipeline with unknown rejection
│   └── main.py           # Entry point — full training pipeline
├── yolo/                 # YOLO object detection
│   └── detector.py       # YOLO inference (cat/dog detection)
├── app.py                # Gradio UI (CNN classifier + YOLO detector)
├── models/               # Model weight files
│   ├── best_model.pth    # Trained MobileNetV2 (3-class)
│   ├── yolo11x.pt        # YOLO11x (auto-downloaded)
│   ├── temperature.txt   # Calibrated temperature
│   └── threshold.txt     # Unknown rejection threshold
├── .env                  # Environment variables
└── requirements.txt
```

## Quick Start

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add KAGGLE_TOKEN to .env
```

## App (CNN + YOLO in one UI)

```bash
python app.py
```

Two tabs:
- **CNN Classifier** — classifies the whole image as **Cat**, **Dog**, or **Unknown**
- **YOLO Detector** — detects multiple cats/dogs with bounding boxes

## CNN — Train a 3-Class Classifier

```bash
python -m cnn.main
```

Requires `KAGGLE_TOKEN` in `.env`.

### What happens during training

1. **Dataset**: Downloads the Kaggle Cats vs Dogs dataset (~25k images) + automatically downloads Caltech 256 (~1.18GB) and filters out animal categories, keeping ~23k non-animal images (tools, vehicles, furniture, buildings, etc.) for the "Other" class.
2. **Model**: MobileNetV2 with a 3-output classifier head (Cat=0, Dog=1, Other=2).
3. **Phase 1** (10 epochs): Only the classifier head trains (backbone frozen), LR=1e-3.
4. **Phase 2** (15 epochs): Top backbone layers (14–18) unfrozen for fine-tuning, LR=1e-5.
5. **Temperature scaling**: Post-hoc calibration optimizes a temperature parameter to produce well-calibrated softmax probabilities.
6. **Evaluation**: Reports confusion matrix, precision, recall, F1 per class.

### Loading an existing binary model

If `models/best_model.pth` exists from a previous binary training run, `cnn.main` automatically:
- Detects that it's a binary (1-output) checkpoint
- Transfers the old Cat/Dog weights to the new 3-class head
- Initializes the "Other" logit with small random weights
- Continues fine-tuning

### Inference with confidence threshold

```python
from cnn.inference import Classifier
from cnn.model import load_pretrained_model

model, _, _, _ = load_pretrained_model("models/best_model.pth")
clf = Classifier(model, temperature=1.2, unknown_threshold=0.6)

label, confidence, all_probs = clf.predict("photo.jpg")
# label → "Cat", "Dog", or "Unknown"
# all_probs → [prob_cat, prob_dog, prob_other]
```

Predictions below the `unknown_threshold` are rejected as **Unknown**.

## Data Augmentation

| Augmentation | Training | Validation |
|---|---|---|
| RandomResizedCrop (0.7–1.0) | Yes | No (CenterCrop) |
| RandomHorizontalFlip (p=0.5) | Yes | No |
| RandomRotation (±15°) | Yes | No |
| ColorJitter (brightness, contrast, sat, hue) | Yes | No |
| GaussianBlur (p=0.2) | Yes | No |
| RandomAffine (translate ±10%) | Yes | No |
| Normalize (ImageNet stats) | Yes | Yes |

## Configuration

Set in `cnn/config.py` or override via `.env`:

| Variable | Default | Description |
|---|---|---|
| `KAGGLE_TOKEN` | — | Kaggle API token |
| `MODELS_DIR` | `models` | Directory for model weights |
| `BATCH_SIZE` | `32` | Images per batch |
| `EPOCHS_PHASE1` | `10` | Frozen-backbone training epochs |
| `EPOCHS_PHASE2` | `15` | Fine-tuning epochs |
| `LR_PHASE1` | `1e-3` | Learning rate for phase 1 |
| `LR_PHASE2` | `1e-5` | Learning rate for phase 2 |
| `WEIGHT_DECAY` | `1e-4` | AdamW weight decay |
| `OTHER_SOURCE` | `caltech256` | "Other" dataset source (`caltech256`, `svhn`, or a directory path) |
| `CONF_THRESHOLD` | `0.05` | YOLO confidence threshold |

## Evaluation Metrics

```bash
python -m cnn.main
```

Output includes:
- **Loss** (CrossEntropy)
- **Accuracy** (overall)
- **Per-class**: Precision, Recall, F1, Support
- **Confusion Matrix**: raw counts of predicted vs actual
- **OOD sample test**: runs inference on example non-animal images

## Requirements

- Python 3.10+
- PyTorch 2.x
- torchvision
- kagglehub
- ultralytics (YOLO)
- gradio (UI)
