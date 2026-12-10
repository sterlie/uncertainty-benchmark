from __future__ import annotations
import os
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import PIL.Image as Image
import torch
from torchvision import transforms




def build_mcr_val_transform(image_size: int = 224, downsample_factor: int = 1, upsample_mode: str = "bilinear"):
    tfms = [
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(int(image_size)),
        transforms.ToTensor(),
    ]
    tfms.append(transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
    return transforms.Compose(tfms)


def build_mcr_train_transform(image_size: int = 224, downsample_factors=None, upsample_mode: str = "bilinear"):
    """downsample_factors: if given, each training image is degraded with a factor drawn uniformly
    from this list (see RandomDownUpsample), after augmentation and before normalization."""
    tfms = [
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(int(image_size), scale=(0.7, 1.0)),
        transforms.RandomApply([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ], p=0.7),
        transforms.ToTensor(),
    ]
    tfms.append(transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
    return transforms.Compose(tfms)


def prepare_mcr_table(
    metadata_csv: str,
    groundtruth_csv: str,
    subject_csv: str,
    image_csv: str,
    images_dir: str,
    lesion_id_col: str = "lesion_id",
    image_id_col: str = "image_id",
    subject_id_col: str = "subject_id",
    label_col: str = "lesion_diagnosis",
    image_format: str = "png",
) -> pd.DataFrame:
    """Build normalized MCR-SL dataframe with multiclass labels and resolved image paths."""
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"ISIC metadata csv not found: {metadata_csv}")
    if not os.path.exists(groundtruth_csv):
        raise FileNotFoundError(f"ISIC groundtruth csv not found: {groundtruth_csv}")

    meta = pd.read_csv(metadata_csv)
    gt = pd.read_csv(groundtruth_csv)
    subject = pd.read_csv(subject_csv)
    image = pd.read_csv(image_csv)

    if lesion_id_col not in image.columns or lesion_id_col not in gt.columns:
        raise ValueError(
            f"lesion_id_col '{lesion_id_col}' must exist in both image_metadata and groundtruth"
        )
    if subject_id_col not in subject.columns or subject_id_col not in gt.columns:
            raise ValueError(
                f"subject_id_col '{subject_id_col}' must exist in both subject_metadata and groundtruth"
            )

    gt = subject.merge(gt, on=subject_id_col, how="inner")
    gt = gt.merge(image[image['modality']=="dermoscopy"], on=lesion_id_col, how="left")

    meta = meta.groupby(image_id_col).agg({'certainty':['mean','median'], 'time':'mean', 'diagnosis':'nunique', 'image_rating':'mean'})
    meta.columns = ['_'.join(col).strip('_') for col in meta.columns]
    merged = meta.merge(gt, on=image_id_col, how="inner")
    merged = merged[merged[label_col]!='UNK']

    if len(merged) == 0:
        raise ValueError("ISIC metadata/groundtruth merge is empty. Check lesion_id and subject_id values.")

    # save groundtruth class label in '_class_name' row 
    # save groundtruth class label as a float32 multilabel vector
    merged["label"] = pd.factorize(merged[label_col])[0]
    merged["image_id"] = merged[image_id_col].astype(str)

    # handle if images are saved in a nested dir
    merged["image_path"] = merged["image_id"].map(lambda i: os.path.join(images_dir, f"{i}.{image_format}"))

    return merged


def build_mcr_subgroup_slices(df: pd.DataFrame, subgroup: str) -> Dict[str, pd.DataFrame]:
    """Split an ISIC dataframe into subgroup-specific slices (moving ood)"""
    if subgroup == "certainty_mean":
        col = "certainty_mean"
        return {
            f"{c}_certain_mean": df[df[col]==c] for c in df[col].unique()
        }

    if subgroup == "certainty_median":
            col = "certainty_median"
            return {
                f"{c}_certain_median": df[df[col]==c] for c in df[col].unique()
            }

    if subgroup == "disagreement":
        col = "diagnosis_nunique"
        return {f"level_{d}": df[df[col]==d] for d in range(1,5)}

    if subgroup == "quality":
        col = "image_rating_mean"
        return {
            "level_1": df[df[col] <= 2.5],
            "level_2": df[(df[col] > 2.5) & (df[col] <= 5)],
            "level_3": df[(df[col] > 5) & (df[col] <= 7.5)],
            "level_4": df[df[col] > 7.5],
        }

    if subgroup == "time_mean":
        col = "time"
        return {
            "<20s": df[df[col] < 20],
            "20-30s": df[(df[col] >= 20) & (df[col] < 30)],
            "30-60s": df[(df[col] >= 30) & (df[col] < 60)],
            ">=1min": df[df[col] >= 60]
        }

    if subgroup == "lesion_size":
        col = "diameter"
        return {
            "small": df[df[col]<=6],
            "medium": df[(df[col]>6) & (df[col]<=12)],
            "large": df[df[col]>12],
        }

    if subgroup == "age":
        col = "age"
        return {
            "under_30": df[df[col] <= 30],
            "40": df[(df[col] > 30) & (df[col] <= 40)],
            "50": df[(df[col] > 40) & (df[col] <= 50)],
            "60": df[(df[col] > 50) & (df[col] <= 60)],
            "70": df[(df[col] > 60) & (df[col] <= 70)],
            "80": df[(df[col] > 70) & (df[col] <= 80)],
            "above_80": df[df[col] > 80]
        }

    if subgroup == "sunburn_response":
        col = ""
        return {
            "dark": df[df[col] == "Brown without first becoming red"],
            "medium": df[df[col] == "Red"],
            "light": df[df[col] == "Red with pain"],
        }


    raise ValueError(
        f"Unknown ISIC subgroup '{subgroup}'. Expected one of: age, skin_tone, hair, drop, ink."
    )


class MCRDataset(torch.utils.data.Dataset):
    """Custom dataset for ISIC images."""

    def __init__(self, img_dir, groundtruth_csv_file, transform=None):
        super(MCRDataset, self).__init__()

        self.images = []
        self.labels = []

        for _, row in groundtruth_csv_file.iterrows():
            if "image_path" in groundtruth_csv_file.columns:
                self.images.append(str(row["image_path"]))
            else:
                self.images.append(os.path.join(img_dir, str(row["image_id"]) + ".jpg"))
            # label is a scalar class index (argmax of the one-hot vector)
            self.labels.append(int(row["label"]))

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.images[idx]).convert("RGB"))
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.asarray(image))
        return image.float(), label
