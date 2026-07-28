import os
import tarfile
import urllib.request

import kagglehub
import torch
from PIL import ImageFile
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder

from cnn.config import (
    BATCH_SIZE,
    CATS_DOGS_SLUG,
    DATASET_OUT_DIR,
    IMG_SIZE,
    OTHER_DATA_DIR,
    OTHER_SOURCE,
    TRAIN_SPLIT,
    VAL_SPLIT,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

CALTECH256_URL = (
    "https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar"
)
CALTECH256_SUBDIR = "256_ObjectCategories"

ANIMAL_KEYWORDS = {
    "bear", "beaver", "bull", "camel", "cat", "cattle", "chimpanzee", "cockroach",
    "crocodile", "deer", "dog", "dolphin", "duck", "elephant", "elk", "fish",
    "flamingo", "frog", "giraffe", "goat", "gorilla", "hedgehog", "horse",
    "hummingbird", "ibis", "kangaroo", "koala", "leopard", "lion", "lizard",
    "llama", "lobster", "lynx", "monkey", "moth", "newt", "ostrich", "owl",
    "panda", "parrot", "penguin", "pig", "pigeon", "platypus", "porcupine",
    "possum", "rabbit", "raccoon", "raven", "rhino", "rooster", "scorpion",
    "seal", "shark", "sheep", "shrimp", "skunk", "snail", "snake", "spider",
    "squirrel", "swan", "tiger", "toad", "tortoise", "turtle", "walrus",
    "whale", "wolf", "worm", "zebra", "buffalo", "bison", "butterfly",
    "dragonfly", "grasshopper", "ladybug", "crab", "crayfish", "starfish",
    "stingray", "bat", "swordfish", "clown-fish", "goldfish", "jellyfish",
    "octopus", "seahorse", "squid", "clam", "oyster", "caterpillar",
    "centipede", "beetle", "ant", "bee", "fly", "mosquito", "cockatoo",
    "crow", "eagle", "falcon", "goose", "hawk", "heron", "parakeet",
    "pelican", "roadrunner", "seagull", "sparrow", "swallow", "turkey",
    "vulture", "woodpecker", "chimp", "dinosaur", "t-rex", "sauropod",
    "stegosaurus", "triceratops", "velociraptor", "pterodactyl",
    "people", "person", "face", "head", "woman", "man", "baby", "cowboy",
    "skull", "skeleton", "foot", "hand", "cartman", "minotaur", "unicorn",
}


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


class NonAnimalImageFolder(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples = []
        self._load_samples(root)

    def _load_samples(self, root):
        categories = sorted(os.listdir(root))
        for cat in categories:
            cat_path = os.path.join(root, cat)
            if not os.path.isdir(cat_path):
                continue
            cat_name = cat.split(".", 1)[-1].lower() if "." in cat else cat.lower()
            if any(kw in cat_name for kw in ANIMAL_KEYWORDS):
                continue
            for fname in sorted(os.listdir(cat_path)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".gif", ".bmp")):
                    self.samples.append(os.path.join(cat_path, fname))
        print(f"Non-animal images from Caltech256: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        img = ImageFile.Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 2


def download_cats_dogs():
    path = kagglehub.dataset_download(CATS_DOGS_SLUG, output_dir=DATASET_OUT_DIR)
    print("Cats & Dogs dataset downloaded to:", path)
    return path


def download_caltech256():
    tar_path = os.path.join(OTHER_DATA_DIR, "256_ObjectCategories.tar")
    extract_dir = os.path.join(OTHER_DATA_DIR, "caltech256")
    categories_dir = os.path.join(extract_dir, CALTECH256_SUBDIR)

    if os.path.isdir(categories_dir):
        print(f"Caltech256 already extracted at: {categories_dir}")
        return categories_dir

    os.makedirs(OTHER_DATA_DIR, exist_ok=True)

    if not os.path.isfile(tar_path):
        print(f"Downloading Caltech256 from {CALTECH256_URL} ...")
        req = urllib.request.Request(
            CALTECH256_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; PyTorch)"},
        )
        with urllib.request.urlopen(req) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(tar_path, "wb") as f:
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100 // total
                        print(f"\r  Downloading: {pct}% ({downloaded//1024**2}MB/{total//1024**2}MB)", end="")
        print()

    print("Extracting tar file (this may take a while)...")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=extract_dir)
    print(f"Caltech256 extracted to: {extract_dir}")
    return categories_dir


def get_other_dataset(transform):
    if OTHER_SOURCE == "caltech256":
        cat_dir = download_caltech256()
        return NonAnimalImageFolder(cat_dir, transform=transform)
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
            "Set OTHER_SOURCE='caltech256' or 'svhn' for automatic download."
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
        return torch.utils.data.Subset(new_ds, subset.indices)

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
