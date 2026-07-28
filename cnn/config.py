import os
import torch

# How many images to process at once before updating weights
# Larger = faster but uses more memory; 32 is a good balance
BATCH_SIZE = 32

# How many times to loop through the entire training dataset
# More epochs = more learning, but too many = overfitting
EPOCHS = 5

# Learning rate: controls how much weights change per update
# Too high = unstable, too low = slow learning
LR = 1e-3

# Automatically use GPU if available (CUDA), otherwise CPU
# GPU is much faster for deep learning
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Resize all images to this size (MobileNetV2 expects 224x224)
IMG_SIZE = 224

# Kaggle dataset identifier for the Cats vs Dogs dataset
DATASET_SLUG = "shaunthesheep/microsoft-catsvsdogs-dataset"
DATASET_OUT_DIR = "/Users/intikom/Documents/private/cnn-sample/datasets"

# How to split the data:
# 80% for training, 10% for validation (tune hyperparams), 10% for test (final score)
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1

# Read Kaggle token from environment variable first
KAGGLE_TOKEN = os.environ.get("KAGGLE_TOKEN", "")
# If not set, try loading from .env file (so you don't hardcode secrets)
if not KAGGLE_TOKEN:
    from dotenv import load_dotenv
    load_dotenv()
    KAGGLE_TOKEN = os.environ.get("KAGGLE_TOKEN", "")

# Kaggle library reads this env var to authenticate
os.environ["KAGGLE_API_TOKEN"] = KAGGLE_TOKEN
