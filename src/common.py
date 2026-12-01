"""Shared settings, data loading and model definitions."""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

IMG_SIZE = 224
MODEL_NAMES = ["custom_cnn", "resnet50", "mobilenet_v3", "efficientnet_b0"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_split(root, name):
    """Find the train/valid/test folder, ignoring upper/lower case."""
    for p in Path(root).iterdir():
        if p.is_dir() and p.name.lower() == name:
            return p
    raise FileNotFoundError(f"No '{name}' folder inside {root}")


# ToTensor() scales pixel values to [0, 1].
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# Augmentation is used on training images only.
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),  # crop + zoom
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.25, contrast=0.2),
    transforms.ToTensor(),
])


def get_loaders(root, batch_size=32, workers=2):
    loaders = {}
    for split in ["train", "valid", "test"]:
        ds = datasets.ImageFolder(find_split(root, split),
                                  transform=train_tf if split == "train" else eval_tf)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=split == "train",
                                    num_workers=workers, pin_memory=DEVICE == "cuda")
    classes = loaders["train"].dataset.classes
    for split, dl in loaders.items():
        if dl.dataset.classes != classes:
            raise ValueError(f"Class folders in '{split}' differ from train: {dl.dataset.classes}")
    return loaders, classes


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class Pretrained(nn.Module):
    """ImageNet backbone. Takes [0, 1] images and applies ImageNet normalisation itself."""

    def __init__(self, name, num_classes=2, weights=True):
        super().__init__()
        w = "DEFAULT" if weights else None
        if name == "resnet50":
            net = models.resnet50(weights=w)
            net.fc = nn.Linear(net.fc.in_features, num_classes)
            self.head = net.fc
        elif name == "mobilenet_v3":
            net = models.mobilenet_v3_large(weights=w)
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
            self.head = net.classifier
        elif name == "efficientnet_b0":
            net = models.efficientnet_b0(weights=w)
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
            self.head = net.classifier
        else:
            raise ValueError(f"Unknown model: {name}")
        self.net = net
        self.frozen = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def freeze(self, frozen):
        """Freeze the backbone and train only the classifier head (or unfreeze all)."""
        self.frozen = frozen
        for p in self.net.parameters():
            p.requires_grad = not frozen
        for p in self.head.parameters():
            p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if mode and self.frozen:
            # Keep frozen BatchNorm statistics unchanged.
            for m in self.net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(name, num_classes=2, weights=True):
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    return Pretrained(name, num_classes, weights)
