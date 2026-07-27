# Changelog

## v1.0 — 2026-07-27

### Added
- Initial release of Cat vs Dog classifier using MobileNetV2 transfer learning
- Training pipeline: data download, model building, training loop with validation
- Evaluation script for test set accuracy and loss
- Training loss visualization (training_report.png)
- Gradio UI app (`app.py`) for interactive image inference
- Configuration via `config.py` with environment-based Kaggle token

### Changed
- Replaced MobileNetV2 classifier with YOLOv8 object detection
- App now detects and draws bounding boxes for all cats and dogs in an image
- Reorganized project into `app/`, `training/`, and `models/` directories
- Model save path configurable via `MODELS_DIR` in `.env`
- Updated README with new structure and usage instructions
