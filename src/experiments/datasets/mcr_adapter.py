from __future__ import annotations

import hashlib
import os
from typing import Dict

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedKFold, train_test_split, StratifiedGroupKFold

from torch.utils.data import DataLoader

from src.datasets.mcr import (
    build_mcr_subgroup_slices,
    build_mcr_train_transform,
    build_mcr_val_transform,
    prepare_mcr_table,
    MCRDataset
)
from src.experiments.datasets.base import (
    DatasetExperimentAdapter,
    LoaderBundle,
    cv_fold_indices,
    subset_df,
    with_fold,
)

def _read_merged_table(cfg: DictConfig) -> pd.DataFrame:
    data_root = str(cfg.dataset.get("data_root", cfg.data.root))
    metadata_csv = str(cfg.dataset.get("metadata_csv", os.path.join(data_root, "metadata.csv")))
    groundtruth_csv = str(cfg.dataset.get("groundtruth_csv", os.path.join(data_root, "groundtruth.csv")))
    subject_csv = str(cfg.dataset.get("subject_csv", "subject.csv"))
    image_csv = str(cfg.dataset.get("image_csv", "image.csv"))
    lesion_col = str(cfg.dataset.get("lesion_id_col", "lesion_id"))
    image_id_col = str(cfg.dataset.get("image_id_col", "image_id"))
    label_col = str(cfg.dataset.get("label_col", "label"))
    image_format = str(cfg.dataset.get("image_format", "png"))
    images_dir = str(cfg.dataset.get("images_dir", os.path.join(data_root, "images")))
    
    return prepare_mcr_table(
        metadata_csv=metadata_csv,
        groundtruth_csv=groundtruth_csv,
        subject_csv=subject_csv,
        image_csv=image_csv,
        images_dir=images_dir,
        lesion_id_col=lesion_col,
        image_id_col=image_id_col,
        label_col=label_col,
        image_format=image_format,
    )


def _make_loader(
    df: pd.DataFrame,
    cfg: DictConfig,
    shuffle: bool,
    train: bool = False,
    downsample_factor: int = 1,
    train_downsample_factors=None,
) -> DataLoader:
    image_size = int(cfg.dataset.get("image_size", 224))
    batch_size = int(cfg.dataset.batch_size)
    num_workers = int(cfg.dataset.get("num_workers", 0))
    images_dir = str(cfg.dataset.get("images_dir", os.path.join(str(cfg.dataset.get("data_root", cfg.data.root)), "images")))
    if train:
        transform = build_mcr_train_transform(
            image_size,
            downsample_factors=train_downsample_factors,
            upsample_mode=str(cfg.experiment.get("upsample_mode", "bilinear")),
        )
    else:
        transform = build_mcr_val_transform(
            image_size,
            downsample_factor=downsample_factor,
            upsample_mode=str(cfg.experiment.get("upsample_mode", "bilinear")),
        )

    ds = MCRDataset(
        img_dir=images_dir,
        groundtruth_csv_file=df[["image_id", "image_path", "label"]].reset_index(drop=True),
        transform=transform,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )
        
        
def _split_single(cfg: DictConfig, df: pd.DataFrame, label_col:str="label", group_col:str="patient_id", mode="single"):
    train_subset = cfg.dataset.get("train_subset", None)
    test_subset = cfg.dataset.get("test_subset", None)

    # One row per patient
    patients = df[group_col].unique()

    train_patients, test_patients = train_test_split(
        patients,
        test_size=float(cfg.dataset.get("test_ratio", 0.2)),
        random_state=int(cfg.seed),
    )

    train_patients, val_patients = train_test_split(
            train_patients,
            test_size=float(cfg.dataset.get("val_ratio", 0.2)),
            random_state=int(cfg.seed),
        )

    train_df = df[df[group_col].isin(train_patients)]
    val_df = df[df[group_col].isin(val_patients)]
    test_df = df[df[group_col].isin(test_patients)]
    if mode=="single":
        test_df = test_df[~test_df['certainty_mean'].isna()]

    train_df = subset_df(train_df.reset_index(drop=True), train_subset)
    val_df = subset_df(val_df.reset_index(drop=True), test_subset)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


def _split_kfold(cfg: DictConfig, df: pd.DataFrame, label_col:str="label", group_col:str="patient_id", mode="single"):
    cv_cfg = cfg.dataset.get("cv", {})
    n_splits = int(cv_cfg.get("n_splits", 5))
    if cv_cfg.get("fold_index", None) is None:
        raise ValueError(
            "dataset.cv.fold_index is null (run every fold): pick one fold with with_fold(cfg, k), "
            "or use iter_isic_splits to get all of them."
        )
    fold_index = int(cv_cfg.fold_index)
    seed = int(cv_cfg.get("seed", cfg.seed))
    
    if fold_index < 0 or fold_index >= n_splits:
        raise ValueError(f"dataset.cv.fold_index={fold_index} must be in [0, {n_splits - 1}]")
    
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(df, y=df[label_col], groups=df[group_col]))
    trainval_idx, test_idx = splits[fold_index]

    train_df = df.iloc[trainval_idx].reset_index(drop=True)
    val_df = df.iloc[test_idx].reset_index(drop=True)
    test_df = val_df.copy().reset_index(drop=True)

    train_subset = cfg.dataset.get("train_subset", None)
    test_subset = cfg.dataset.get("test_subset", None)

    train_df = subset_df(train_df.reset_index(drop=True), train_subset)
    val_df = subset_df(val_df.reset_index(drop=True), test_subset)
    test_df = subset_df(test_df.reset_index(drop=True), test_subset)
    if mode=="single":
        test_df = test_df[~test_df['certainty_mean'].isna()]
    return train_df, val_df, test_df


def iter_mcr_splits(cfg: DictConfig, df: pd.DataFrame, label_col:str="lable", group_col:str="patient_id"):
    """Yield (fold_cfg, train_df, val_df, test_df) for every split a run uses: one per CV fold
    (all folds when dataset.cv.fold_index is null), or the single split when CV is off."""
    if not bool(cfg.dataset.get("cv", {}).get("enabled", False)):
        yield (cfg, *_split_single(cfg, df))
        return
    for fold in cv_fold_indices(cfg):
        fold_cfg = with_fold(cfg, fold)
        yield (fold_cfg, *_split_kfold(fold_cfg, df, label_col, group_col))



def build_mcr_loaders(cfg: DictConfig, distortion_pattern: str = "plain") -> LoaderBundle:
    merged = _read_merged_table(cfg)

    pattern = str(distortion_pattern) if str(distortion_pattern) else "plain"

    subgroup_patterns_single = {"certainty_mean", "certainty_median", "disagreement", "quality", "time"}
    subgroup_patterns = {"lesion_size", "age", "sunburn_response"}


    cv_enabled = bool(cfg.dataset.get("cv", {}).get("enabled", False))
    label_col = cfg.dataset.get("label_col", "label")
    group_col = cfg.dataset.get("group_col", "patient_id")
    if cv_enabled:
        if pattern in subgroup_patterns_single:
            train_df, val_df, test_df = _split_kfold(cfg, merged, label_col, group_col, mode="single")
        else:
            train_df, val_df, test_df = _split_kfold(cfg, merged, label_col, group_col, mode="all")
    else:
        if pattern in subgroup_patterns_single:
            train_df, val_df, test_df = _split_single(cfg, merged, label_col, group_col, mode="single")
        else:
            train_df, val_df, test_df = _split_single(cfg, merged, label_col, group_col, mode="all")

    print(len(train_df), len(val_df), len(test_df))

    train_loader = _make_loader(train_df, cfg, shuffle=True, train=True)
    val_loader = _make_loader(val_df, cfg, shuffle=False)


    if pattern in subgroup_patterns_single or pattern in subgroup_patterns:
        subgroup_frames = build_mcr_subgroup_slices(test_df, pattern)
        eval_loaders = {
            name: _make_loader(sub_df, cfg, shuffle=False)
            for name, sub_df in subgroup_frames.items()
            if len(sub_df) > 0
        }
        if not eval_loaders:
            raise ValueError(
                f"All subgroup slices for '{pattern}' are empty. "
                "Check that metadata includes the required subgroup columns."
            )
        level_names = list(eval_loaders.keys())
    else:
        eval_loaders = {pattern: _make_loader(test_df, cfg, shuffle=False)}
        level_names = [pattern]

    return train_loader, val_loader, eval_loaders, level_names


class MCRExperimentAdapter(DatasetExperimentAdapter):
    """MCR-SL adapter supporting single split and optional stratified k-fold."""

    def build_loaders(self, cfg: DictConfig, distortion_pattern: str) -> LoaderBundle:
        return build_mcr_loaders(cfg, distortion_pattern=distortion_pattern)

    def supports_cross_validation(self) -> bool:
        return True
