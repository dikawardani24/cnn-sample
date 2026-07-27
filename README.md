# Cats vs Dogs — PyTorch Project

## Pipeline Overview

```
main.py  ──►  data.py  ──►  model.py  ──►  train.py  ──►  evaluate.py
                  │              │              │               │
           download ds      build model     loop epochs      test final
           split train/     freeze CNN      per batch:       accuracy + loss
           val/test         replace head    forward → loss
                                            backward → step
                                            validate after
                                            each epoch
                                            save best model
```

---

## Module by Module

### `config.py` — Why called first?

Holds all settings in one place so you don't hardcode numbers everywhere.

| Variable | What it does |
|---|---|
| `BATCH_SIZE = 32` | How many images processed at once |
| `EPOCHS = 5` | How many times the model sees the full dataset |
| `LR = 1e-3` | Learning rate — how big each update step is |
| `DEVICE` | Auto-detect GPU (CUDA) or fallback to CPU |
| `IMG_SIZE = 224` | Resize all images to 224×224 (MobileNetV2 input size) |
| `DATASET_SLUG` | Which Kaggle dataset to download |
| `TRAIN_SPLIT / VAL_SPLIT` | How to split data: 80% train, 10% val, 10% test |
| `KAGGLE_TOKEN` | Reads from `.env` so your token isn't hardcoded |

---

### `data.py` — Why called first?

Prepares the actual images the model will learn from.

| Function | What it does | Why needed |
|---|---|---|
| `download_dataset()` | Downloads Cats vs Dogs from Kaggle | Model needs data to learn |
| `SafeImageFolder` | Loads images, skips corrupted files gracefully | Some images in dataset are broken — without this, training crashes |
| `get_transform()` | Resizes to 224×224, flips randomly (augmentation), converts to tensor | Model expects fixed-size tensor input; augmentation prevents overfitting |
| `get_dataloaders()` | Splits data → wraps in Loaders that feed batches | Loader handles shuffling, batching, parallel loading automatically |

**Why `get_dataloaders()` must be called:** It returns `train_loader`, `val_loader`, `test_loader` — without these you have no data to train on.

---

### `model.py` — Why called second?

Defines the neural network architecture.

| Function | What it does | Why needed |
|---|---|---|
| `build_model()` | Loads pretrained MobileNetV2, freezes feature layers, replaces classifier head | Transfer learning — the model already knows basic shapes/edges from ImageNet; we only train the new head to classify cat vs dog |

**Why `build_model()` must be called:** It returns `(model, criterion, optimizer)` — the 3 things every training loop needs:
- `model` — the network that makes predictions
- `criterion` — the loss function that measures how wrong predictions are
- `optimizer` — the algorithm that updates weights to reduce loss

---

### `train.py` — Why called third?

The core loop where learning happens.

| Function | What it does | Why needed |
|---|---|---|
| `train_one_epoch()` | Loops over all batches: forward pass → calculate loss → backward pass (gradients) → optimizer step (update weights) | This is where the model actually learns from data |
| `validate()` | Runs model on validation set without training | Checks if model is improving on unseen data (not just memorizing training data) |
| `train_model()` | Runs epochs = 5 times: train → validate → save if better | Orchestrates full training; returns loss history for plotting |

**Why `train_model()` must be called:** Without it, the model stays untrained (random weights) and predicts nonsense.

**Checkpoint saving:** After each epoch, if validation loss improved, `best_model.pth` is saved. This lets you reload the best version later without retraining.

---

### `evaluate.py` — Why called last?

Final performance measurement on completely unseen data (test set).

| Function | What it does | Why needed |
|---|---|---|
| `evaluate()` | Runs model on test set, computes accuracy (%) and average loss | This is your final grade — accuracy > 80% and loss < 0.2 is excellent |

**Why `evaluate()` must be called:** The test set simulates real-world performance. It was never used during training, so it tells you how well the model generalizes.

---

### `main.py` — The conductor

Orchestrates everything in order:

```
1. Read config
2. get_dataloaders()  →  data ready
3. build_model()       →  model ready
4. train_model()       →  model trained, best model saved
5. evaluate()          →  final accuracy & loss
6. plot_losses()       →  saves training_report.png (graph)
```

**Why you only run this file:** It calls every other module in the correct sequence. Running `python main.py` is the only command you need.

---

## How to Run

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then edit .env with your Kaggle token
python main.py
```
