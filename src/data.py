# Data loading and preprocessing for GTSRB dataset

import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.utils import get_data_dir, set_seed

# ImageNet normalisation stats
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# GTSRB constants
NUM_CLASSES = 43


class GTSRBTestDataset(Dataset):
    """Custom dataset for flat GTSRB test directory with CSV labels."""

    def __init__(self, csv_path, data_dir, class_to_idx=None, transform=None):
        self.df = pd.read_csv(csv_path)
        self.data_dir = data_dir
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir,
                                os.path.basename(row['Path']))
        image = Image.open(img_path).convert('RGB')
        label_str = str(int(row['ClassId']))
        label = self.class_to_idx[label_str] if self.class_to_idx else int(label_str)
        if self.transform:
            image = self.transform(image)
        return image, label


class SubsetWithTransform(Dataset):
    """Wraps a Subset to apply a different transform
    (avoids loading ImageFolder twice)."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        self.dataset = subset.dataset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, label = self.dataset.samples[self.subset.indices[idx]]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(height=64, width=64, train=True):
    # Returns image transforms with augmentation for training, without for eval
    if train:
        return transforms.Compose([
            transforms.Resize((height, width)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.3, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def get_dataloaders(config):
    # Creates train, validation, and test DataLoaders from config dict
    data_dir = get_data_dir()
    height = config['img']['height']
    width = config['img']['width']
    batch_size = config['loader']['batch_size']
    num_workers = config['loader']['num_workers']

    train_dir = os.path.join(data_dir, 'Train')
    test_dir = os.path.join(data_dir, 'Test')

    # Training set with augmentation
    train_transform = get_transforms(height, width, train=True)
    full_train = datasets.ImageFolder(
        root=train_dir,
        transform=train_transform
    )

    # Split into train/validation (80/20)
    set_seed(42)
    train_size = int(0.8 * len(full_train))
    val_size = len(full_train) - train_size
    train_dataset, val_split = torch.utils.data.random_split(
        full_train, [train_size, val_size]
    )

    # Validation set without augmentation (no double ImageFolder scan)
    eval_transform = get_transforms(height, width, train=False)
    valid_dataset = SubsetWithTransform(val_split, eval_transform)

    # Test set from CSV labels
    test_dataset = GTSRBTestDataset(
        csv_path=os.path.join(data_dir, 'Test.csv'),
        data_dir=test_dir,
        class_to_idx=full_train.class_to_idx,
        transform=eval_transform
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin
    )

    class_names = full_train.classes

    return train_loader, valid_loader, test_loader, class_names
