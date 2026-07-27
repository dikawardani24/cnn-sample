# Cats vs Dogs — PyTorch Project

Classify and detect cats and dogs using CNN (MobileNetV2) and YOLO.

## Directory Structure

```
├── cnn/             # CNN binary classifier (training & evaluation)
│   ├── config.py    # Hyperparameters & settings
│   ├── data.py      # Dataset download & DataLoaders
│   ├── model.py     # MobileNetV2 classifier builder
│   ├── train.py     # Training & validation loop
│   ├── evaluate.py  # Test set evaluation
│   └── main.py      # Entry point — run full training pipeline
├── yolo/            # YOLO object detection
│   └── detector.py  # YOLO inference (cat/dog detection)
├── app/             # Gradio UI app
│   └── app.py       # UI with tabs for CNN classifier & YOLO detector
├── models/          # Model weight files
│   ├── best_model.pth   # Trained MobileNetV2
│   ├── yolo11x.pt       # YOLO11x (auto-downloaded)
│   └── ...
├── .env             # Environment variables
└── requirements.txt
```

## Quick Start

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## App (CNN + YOLO in one UI)

```bash
python -m app.app
```

Two tabs:
- **CNN Classifier** — classifies the whole image as Cat or Dog
- **YOLO Detector** — detects multiple cats/dogs with bounding boxes

## CNN — Train a Binary Classifier

```bash
python -m cnn.main
```

Requires `KAGGLE_TOKEN` in `.env`. Trains MobileNetV2 on Kaggle Cats vs Dogs dataset and saves to `models/best_model.pth`.

## Configuration

Set in `.env`:

| Variable | Default | Description |
|---|---|---|
| `KAGGLE_TOKEN` | — | Kaggle API token |
| `MODELS_DIR` | `models` | Directory for model weights |
| `MODEL_NAME` | `yolo11x.pt` | YOLO model filename |
| `CONF_THRESHOLD` | `0.05` | YOLO confidence threshold |
