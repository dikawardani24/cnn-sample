import os
import torch

BATCH_SIZE = 32
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 15
LR_PHASE1 = 1e-3
LR_PHASE2 = 1e-5
WEIGHT_DECAY = 1e-4

NUM_CLASSES = 3
CLASS_NAMES = ["Cat", "Dog", "Other"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224

CATS_DOGS_SLUG = "shaunthesheep/microsoft-catsvsdogs-dataset"
DATASET_OUT_DIR = "/Users/intikom/Documents/private/cnn-sample/datasets"

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1

OTHER_SOURCE = "caltech256"
OTHER_DATA_DIR = "/Users/intikom/Documents/private/cnn-sample/datasets/other"

KAGGLE_TOKEN = os.environ.get("KAGGLE_TOKEN", "")
if not KAGGLE_TOKEN:
    from dotenv import load_dotenv
    load_dotenv()
    KAGGLE_TOKEN = os.environ.get("KAGGLE_TOKEN", "")
os.environ["KAGGLE_API_TOKEN"] = KAGGLE_TOKEN
