# Changelog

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
