import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_image_path(row, data_dir):
    """Cross-platform path resolution using relative path first, then image_id fallback."""
    rel = str(row.get("image_rel_path", "")).replace("\\", "/")
    if rel:
        p = os.path.join(data_dir, *rel.split("/"))
        if os.path.exists(p):
            return p
    image_id = str(row["image_id"])
    p2 = os.path.join(data_dir, "images", f"{image_id}.jpg")
    if os.path.exists(p2):
        return p2
    abs_p = str(row.get("image_abs_path", ""))
    if abs_p and os.path.exists(abs_p):
        return abs_p
    raise FileNotFoundError(f"Cannot locate image for {image_id} under {data_dir}")


def build_transforms(img_size=224, is_train=True, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Dermoscopy-specific augmentation pipeline:
    - Dermoscopy images are rotation-invariant -> full 360-deg rotation + H/V flips + random resized crop.
    - Color cues (blue-white veil, red/purple lacunae, pigment network shades) are clinically critical
      -> keep ColorJitter conservative (mild brightness/contrast, very gentle saturation/hue).
    """
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.75, 1.0),
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=180, interpolation=transforms.InterpolationMode.BICUBIC)],
                p=0.7,
            ),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)],
                p=0.5,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        resize_size = int(round(img_size * 256 / 224))
        return transforms.Compose([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


class HAM10000Dataset(Dataset):
    def __init__(self, df, data_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform
        self.paths = [resolve_image_path(row, data_dir) for _, row in self.df.iterrows()]
        if "label_idx" in self.df.columns:
            self.labels = self.df["label_idx"].astype(int).tolist()
        else:
            self.labels = [LABEL_TO_IDX[dx] for dx in self.df["dx"]]
        self.image_ids = self.df["image_id"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx], self.image_ids[idx]


def make_weighted_sampler(labels, power=1.0):
    """
    Build WeightedRandomSampler to handle HAM10000 class imbalance (nv 67% vs df 1.1%).
    power=1.0 -> full inverse-frequency balancing (as used in PanDerm);
    power=0.5 -> square-root softened balancing (less oversampling of rare classes).
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(labels_arr, minlength=len(CLASS_NAMES)).astype(np.float64)
    class_weights = np.where(class_counts > 0, 1.0 / np.power(class_counts, power), 0.0)
    sample_weights = class_weights[labels_arr]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels_arr),
        replacement=True,
    )


def compute_class_weights(labels, num_classes=len(CLASS_NAMES), power=0.5):
    """Compute softened inverse-frequency class weights for CrossEntropyLoss."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.power(counts, power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def load_splits(data_dir, fold=None):
    """
    Load cleaned train/val/test DataFrames.
    - fold=None: standard 60/20/20 split (train.csv, val.csv, test.csv)
    - fold in 0..4: 5-fold cross-validation using ham10000_clean_all.csv
      (val = selected fold, train = remaining 4 folds, test = selected fold)
    """
    cleaned_dir = os.path.join(data_dir, "cleaned")
    if fold is None:
        train_df = pd.read_csv(os.path.join(cleaned_dir, "train.csv"))
        val_df = pd.read_csv(os.path.join(cleaned_dir, "val.csv"))
        test_df = pd.read_csv(os.path.join(cleaned_dir, "test.csv"))
    else:
        all_df = pd.read_csv(os.path.join(cleaned_dir, "ham10000_clean_all.csv"))
        val_df = all_df[all_df["fold"] == fold].reset_index(drop=True)
        train_df = all_df[all_df["fold"] != fold].reset_index(drop=True)
        test_df = val_df.copy()
    return train_df, val_df, test_df
