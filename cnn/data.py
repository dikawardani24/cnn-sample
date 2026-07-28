import os
import subprocess
from pathlib import Path

import kagglehub
import torch
from PIL import ImageFile
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR100, ImageFolder

from cnn.config import (
    BATCH_SIZE,
    CATS_DOGS_SLUG,
    DATASET_OUT_DIR,
    IMG_SIZE,
    OTHER_DATA_DIR,
    OTHER_SOURCE,
    VAL_SPLIT,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

CIFAR100_COARSE_LABELS = [
    "aquatic mammals", "fish", "flowers", "food containers", "fruit and vegetables",
    "household electrical devices", "household furniture", "insects", "large carnivores",
    "large man-made outdoor things", "large natural outdoor scenes", "large omnivores and herbivores",
    "medium-sized mammals", "non-insect invertebrates", "people", "reptiles",
    "small mammals", "trees", "vehicles 1", "vehicles 2",
]
CIFAR100_FINE_LABELS = [
    "beaver", "dolphin", "otter", "seal", "whale",
    "aquarium fish", "flatfish", "ray", "shark", "trout",
    "orchids", "poppies", "roses", "sunflowers", "tulips",
    "bottles", "bowls", "cans", "cups", "plates",
    "apples", "mushrooms", "oranges", "pears", "sweet peppers",
    "clock", "computer keyboard", "lamp", "telephone", "television",
    "bed", "chair", "couch", "table", "wardrobe",
    "bee", "beetle", "butterfly", "caterpillar", "cockroach",
    "bear", "leopard", "lion", "tiger", "wolf",
    "bridge", "castle", "house", "road", "skyscraper",
    "cloud", "forest", "mountain", "plain", "sea",
    "camel", "cattle", "chimpanzee", "elephant", "kangaroo",
    "fox", "porcupine", "possum", "raccoon", "skunk",
    "crab", "lobster", "snail", "spider", "worm",
    "baby", "boy", "girl", "man", "woman",
    "crocodile", "dinosaur", "lizard", "snake", "turtle",
    "hamster", "mouse", "rabbit", "shrew", "squirrel",
    "maple", "oak", "palm", "pine", "willow",
    "bicycle", "bus", "motorcycle", "pickup truck", "train",
    "lawn-mower", "rocket", "streetcar", "tractor", "tank",
]

NON_ANIMAL_FINE_INDICES = sorted([
    i for i, name in enumerate(CIFAR100_FINE_LABELS)
    if name in {
        "bottles", "bowls", "cans", "cups", "plates",
        "clock", "computer keyboard", "lamp", "telephone", "television",
        "bed", "chair", "couch", "table", "wardrobe",
        "bridge", "castle", "house", "road", "skyscraper",
        "cloud", "forest", "mountain", "plain", "sea",
        "maple", "oak", "palm", "pine", "willow",
        "bicycle", "bus", "motorcycle", "pickup truck", "train",
        "lawn-mower", "rocket", "streetcar", "tractor", "tank",
        "apples", "mushrooms", "oranges", "pears", "sweet peppers",
    }
])


class LabelRemapDataset(Dataset):
    def __init__(self, dataset, old_to_new):
        self.dataset = dataset
        self.old_to_new = old_to_new

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, self.old_to_new(y)


def get_train_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.Lambda(lambda x: x.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.Lambda(lambda x: x.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class SafeImageFolder(ImageFolder):
    def __getitem__(self, index):
        while True:
            try:
                return super().__getitem__(index)
            except Exception:
                index = (index + 1) % len(self.samples)


def download_cats_dogs():
    path = kagglehub.dataset_download(CATS_DOGS_SLUG, output_dir=DATASET_OUT_DIR)
    print("Cats & Dogs dataset downloaded to:", path)
    return path


def download_other_cifar100():
    cifar = CIFAR100(root=OTHER_DATA_DIR, train=True, download=True)
    animal_fine = {
        "beaver", "dolphin", "otter", "seal", "whale",
        "aquarium fish", "flatfish", "ray", "shark", "trout",
        "orchids", "poppies", "roses", "sunflowers", "tulips",
        "bee", "beetle", "butterfly", "caterpillar", "cockroach",
        "bear", "leopard", "lion", "tiger", "wolf",
        "camel", "cattle", "chimpanzee", "elephant", "kangaroo",
        "fox", "porcupine", "possum", "raccoon", "skunk",
        "crab", "lobster", "snail", "spider", "worm",
        "baby", "boy", "girl", "man", "woman",
        "crocodile", "dinosaur", "lizard", "snake", "turtle",
        "hamster", "mouse", "rabbit", "shrew", "squirrel",
    }
    other_indices = [
        i for i, (_, label) in enumerate(cifar)
        if cifar.classes[label] not in animal_fine
    ]
    print(f"CIFAR-100: {len(other_indices)} non-animal images out of {len(cifar)}")
    return torch.utils.data.Subset(cifar, other_indices)


def get_other_dataset(transform):
    if OTHER_SOURCE == "cifar100":
        subset = download_other_cifar100()
        subset.dataset.transform = transform
        return LabelRemapDataset(subset, old_to_new=lambda y: 2)
    elif OTHER_SOURCE == "svhn":
        from torchvision.datasets import SVHN
        dataset = SVHN(root=OTHER_DATA_DIR, split="train", download=True, transform=transform)
        return LabelRemapDataset(dataset, old_to_new=lambda y: 2)
    else:
        if os.path.isdir(OTHER_DATA_DIR):
            dataset = SafeImageFolder(root=OTHER_DATA_DIR, transform=transform)
            return LabelRemapDataset(dataset, old_to_new=lambda y: 2)
        raise FileNotFoundError(
            f"OTHER_DATA_DIR={OTHER_DATA_DIR} not found. "
            "Set OTHER_SOURCE='cifar100' or 'svhn' for automatic download."
        )


def get_dataloaders():
    train_transform = get_train_transform()
    val_transform = get_val_transform()

    cats_dogs_path = download_cats_dogs()
    cd_full = SafeImageFolder(root=f"{cats_dogs_path}/PetImages", transform=train_transform)
    total_cd = len(cd_full)
    cd_train_size = int(TRAIN_SPLIT * total_cd)
    cd_val_size = int(VAL_SPLIT * total_cd)
    cd_test_size = total_cd - cd_train_size - cd_val_size

    cd_train_raw, cd_val_raw, cd_test_raw = random_split(
        cd_full, [cd_train_size, cd_val_size, cd_test_size],
    )

    def _wrap_cd(subset, transform_fn):
        new_ds = SafeImageFolder(root=f"{cats_dogs_path}/PetImages", transform=transform_fn)
        indices = subset.indices
        return torch.utils.data.Subset(new_ds, indices)

    cd_train = _wrap_cd(cd_train_raw, train_transform)
    cd_val = _wrap_cd(cd_val_raw, val_transform)
    cd_test = _wrap_cd(cd_test_raw, val_transform)

    print(f"Cats/Dogs: {len(cd_train)} train, {len(cd_val)} val, {len(cd_test)} test")

    other_full = get_other_dataset(train_transform)
    total_other = len(other_full)
    o_train_size = int(TRAIN_SPLIT * total_other)
    o_val_size = int(VAL_SPLIT * total_other)
    o_test_size = total_other - o_train_size - o_val_size

    o_full_val_test = torch.utils.data.Subset(
        get_other_dataset(val_transform), range(o_train_size, total_other),
    )
    o_val, o_test = random_split(o_full_val_test, [o_val_size, o_test_size])
    o_train = torch.utils.data.Subset(other_full, range(o_train_size))

    print(f"Other:    {len(o_train)} train, {len(o_val)} val, {len(o_test)} test")

    train_dataset = ConcatDataset([cd_train, o_train])
    val_dataset = ConcatDataset([cd_val, o_val])
    test_dataset = ConcatDataset([cd_test, o_test])

    print(f"\nTotal: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
