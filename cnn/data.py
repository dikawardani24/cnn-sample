import subprocess
import kagglehub
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import random_split, DataLoader
from PIL import ImageFile

from cnn.config import BATCH_SIZE, IMG_SIZE, TRAIN_SPLIT, VAL_SPLIT, DATASET_SLUG, DATASET_OUT_DIR

# Tell PIL to still load images that are truncated (incomplete downloads)
# without this, some corrupt images in the dataset crash the training
ImageFile.LOAD_TRUNCATED_IMAGES = True


class SafeImageFolder(ImageFolder):
    # Some images in the dataset are corrupted and cannot be opened
    # __getitem__ is called for each index; if it fails (Exception),
    # we skip to the next image instead of crashing
    def __getitem__(self, index):
        while True:
            try:
                return super().__getitem__(index)
            except Exception:
                index = (index + 1) % len(self.samples)


def get_transform():
    # Compose chains multiple image transformations into one pipeline
    return transforms.Compose([
        # MobileNetV2 expects 224x224 input; resize all images to this
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        # Randomly flip images horizontally during training
        # This is data augmentation: creates more varied training data
        # and helps the model generalize (doesn't overfit to orientation)
        transforms.RandomHorizontalFlip(),
        # Convert PIL image to PyTorch tensor (values 0.0–1.0)
        # PyTorch models can only process tensors, not raw images
        transforms.ToTensor(),
    ])


def download_dataset():
    # Download the Cats vs Dogs dataset from Kaggle Hub
    # Returns the local path where files were saved
    path = kagglehub.dataset_download(DATASET_SLUG, output_dir=DATASET_OUT_DIR)
    print("Dataset downloaded to:", path)
    # Print the first 30 files/folders so you can verify the structure
    result = subprocess.run(["find", path], capture_output=True, text=True)
    lines = result.stdout.strip().split('\n')
    print('\n'.join(lines[:30]))
    return path


def get_dataloaders():
    # Step 1: Download dataset if not already cached
    path = download_dataset()

    # Step 2: Define how to transform each image
    transform = get_transform()

    # Step 3: Load images from folder structure:
    #   PetImages/Cat/xxx.jpg  → label 0
    #   PetImages/Dog/xxx.jpg  → label 1
    # SafeImageFolder handles corrupted files gracefully
    dataset = SafeImageFolder(root=f"{path}/PetImages", transform=transform)

    # Step 4: Split into train (80%), validation (10%), test (10%)
    total = len(dataset)
    train_size = int(TRAIN_SPLIT * total)
    val_size = int(VAL_SPLIT * total)
    test_size = total - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    # Step 5: Wrap datasets in DataLoaders
    # DataLoader automatically:
    #   - Groups images into batches of BATCH_SIZE
    #   - Shuffles data each epoch (train only)
    #   - Loads images in parallel using multiple CPU workers
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    return train_loader, val_loader, test_loader
