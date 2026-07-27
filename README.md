# Cats vs Dogs — PyTorch Project

Classify cats and dogs in images using YOLOv8 (detection) and MobileNetV2 (classification).

## Directory Structure

```
.
├── app/             # Gradio UI app for inference
│   ├── app.py       # Gradio interface
│   └── detector.py  # YOLOv8 object detection
├── training/        # Training pipeline
│   ├── config.py    # Settings (batch size, epochs, dataset, etc.)
│   ├── data.py      # Dataset download & DataLoader setup
│   ├── model.py     # MobileNetV2 binary classifier
│   ├── train.py     # Training & validation loop
│   ├── evaluate.py  # Test set evaluation
│   └── main.py      # Entry point — runs full pipeline
├── models/          # Model weight files
│   ├── best_model.pth   # Trained MobileNetV2 classifier
│   └── yolov8m.pt       # YOLOv8 object detector
├── .env             # Environment variables (MODELS_DIR, KAGGLE_TOKEN)
└── requirements.txt
```

## Quick Start

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # edit if needed
```

## App — Object Detection

Run the Gradio UI to detect cats and dogs in any image:

```bash
python -m app.app
```

Upload an image and the app draws bounding boxes around each cat and dog with confidence scores.

Uses **YOLOv8m** (COCO-pretrained). The model auto-downloads on first run to the directory in `MODELS_DIR` (default: `models/`).

## Training — Binary Classifier

Train a MobileNetV2 classifier on the Kaggle Cats vs Dogs dataset:

```bash
python -m training.main
```

The pipeline:
1. Downloads the dataset from Kaggle (requires `KAGGLE_TOKEN` in `.env`)
2. Splits into 80% train / 10% val / 10% test
3. Builds a MobileNetV2 model with a frozen backbone and new binary classifier head
4. Trains for 5 epochs, saving the best model to `models/best_model.pth`
5. Evaluates on the test set and saves a loss plot

## Configuration

Set these in `.env`:

| Variable | Default | Description |
|---|---|---|
| `KAGGLE_TOKEN` | — | Kaggle API token for dataset download |
| `MODELS_DIR` | `models` | Directory for model weight files |

Training hyperparameters are in `training/config.py`:

| Variable | Default | Description |
|---|---|---|
| `BATCH_SIZE` | 32 | Images per training batch |
| `EPOCHS` | 5 | Full passes over the dataset |
| `LR` | 1e-3 | Learning rate |
| `IMG_SIZE` | 224 | Image resize (MobileNetV2 input) |
