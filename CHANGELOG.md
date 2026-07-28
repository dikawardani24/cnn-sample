# Changelog

## v2.0 — 2026-07-28

### Added
- **3-class classifier** (Cat, Dog, Other) replacing the binary (cat/dog) model
- **Other dataset**: automatically downloads Caltech 256 and filters out animal categories, keeping ~23k non-animal images (tools, vehicles, furniture, buildings, etc.)
- **Advanced data augmentation**: RandomResizedCrop, ColorJitter, RandomRotation, GaussianBlur, RandomAffine, Normalize
- **Staged fine-tuning**: Phase 1 (frozen backbone, train head) → Phase 2 (unfreeze top layers, low LR fine-tune)
- **Temperature scaling** (`cnn/calibrate.py`): post-hoc calibration using L-BFGS optimization
- **Confidence-based unknown rejection** (`cnn/inference.py`): predictions below threshold return "Unknown"
- **Per-class evaluation metrics** (`cnn/evaluate.py`): confusion matrix, precision, recall, F1, support
- **Old checkpoint loader** (`cnn/model.py:load_pretrained_model`): detects binary (1-output) checkpoints and transfers weights to the new 3-class head
- **Early stopping** during training (patience=5)
- **Label smoothing** (0.1) in CrossEntropyLoss
- **Gradient clipping** (max_norm=5.0)
- **Cosine annealing** learning rate schedules for both phases
- OOD sample test in main pipeline (tests non-animal images after training)

### Changed
- Model classifier: `Linear(1280, 1)` → `Linear(1280, 512) → ReLU → BatchNorm1d → Dropout → Linear(512, 3)`
- Loss function: `BCEWithLogitsLoss` → `CrossEntropyLoss` with label smoothing
- Optimizer: `Adam` → `AdamW` with weight decay
- Evaluation: accuracy only → confusion matrix + precision/recall/F1 per class
- Transform pipeline: `Resize + ToTensor` → full augmentation pipeline with Normalize
- `cnn/main.py`: now orchestrates training, calibration, and evaluation
- `app.py`: uses `Classifier` from `cnn.inference` with temperature + threshold

### Fixed
- RGBA (4-channel) images now correctly converted to RGB before inference
- Non-animal images no longer force-classified as Cat or Dog

## v1.0 — 2026-07-27

### Added
- Initial release of Cat vs Dog classifier using MobileNetV2 transfer learning
- Training pipeline: data download, model building, training loop with validation
- Evaluation script for test set accuracy and loss
- Training loss visualization (training_report.png)
- Gradio UI app (`app.py`) for interactive image inference
- Configuration via `config.py` with environment-based Kaggle token
- YOLOv8 object detection replacing MobileNetV2 as the detection engine
- Project reorganized into three modules: `cnn/`, `yolo/`, `app/`
- App now has two tabs: CNN classifier and YOLO detector
- Model paths configurable via `.env` (`MODELS_DIR`, `MODEL_NAME`, `CONF_THRESHOLD`)
