from __future__ import annotations

import hashlib
import os
from typing import Dict

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from src.datasets.isic import (
    DEFAULT_ALL_CLASSES,
    DEFAULT_SELECTED_CLASSES,
    SkinISICDataset,
    build_isic_pc1_slices,
    build_isic_subgroup_slices,
    build_isic_train_transform,
    build_isic_val_transform,
    compute_isic_pc1,
    prepare_isic_table,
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
    lesion_col = str(cfg.dataset.get("lesion_id_col", "lesion_id"))
    image_id_col = str(cfg.dataset.get("image_id_col", "isic_id"))
    image_type_filter = cfg.dataset.get("image_type_filter", None)
    images_dir = str(cfg.dataset.get("images_dir", os.path.join(data_root, "images")))
    nested = bool(cfg.dataset.get("nested_image_folders", False))
    all_classes = cfg.dataset.get("all_classes", DEFAULT_ALL_CLASSES)
    selected_classes = cfg.dataset.get("selected_classes", cfg.dataset.get("six_classes", DEFAULT_SELECTED_CLASSES))

    return prepare_isic_table(
        metadata_csv=metadata_csv,
        groundtruth_csv=groundtruth_csv,
        images_dir=images_dir,
        lesion_id_col=lesion_col,
        image_id_col=image_id_col,
        image_type_filter=image_type_filter,
        all_classes=all_classes,
        selected_classes=selected_classes,
        nested_image_folders=nested,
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
        transform = build_isic_train_transform(
            image_size,
            downsample_factors=train_downsample_factors,
            upsample_mode=str(cfg.experiment.get("upsample_mode", "bilinear")),
        )
    else:
        transform = build_isic_val_transform(
            image_size,
            downsample_factor=downsample_factor,
            upsample_mode=str(cfg.experiment.get("upsample_mode", "bilinear")),
        )

    ds = SkinISICDataset(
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


def _split_single(cfg: DictConfig, df: pd.DataFrame):
    train_subset = cfg.dataset.get("train_subset", None)
    test_subset = cfg.dataset.get("test_subset", None)

    stratify = df["label"].apply(lambda v: int(np.array(v).argmax()))
    train_df, test_df = train_test_split(
        df,
        test_size=float(cfg.dataset.get("test_ratio", 0.2)),
        random_state=int(cfg.seed),
        stratify=stratify,
    )
    train_stratify = train_df["label"].apply(lambda v: int(np.array(v).argmax()))
    train_df, val_df = train_test_split(
        train_df,
        test_size=float(cfg.dataset.get("val_ratio", 0.2)),
        random_state=int(cfg.seed),
        stratify=train_stratify,
    )

    train_df = subset_df(train_df.reset_index(drop=True), train_subset)
    val_df = subset_df(val_df.reset_index(drop=True), test_subset)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


def _split_kfold(cfg: DictConfig, df: pd.DataFrame):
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

    stratify = df["label"].apply(lambda v: int(np.array(v).argmax()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(df, stratify))
    trainval_idx, test_idx = splits[fold_index]

    train_df = df.iloc[trainval_idx].reset_index(drop=True)
    val_df = df.iloc[test_idx].reset_index(drop=True)
    test_df = val_df.copy().reset_index(drop=True)

    train_subset = cfg.dataset.get("train_subset", None)
    test_subset = cfg.dataset.get("test_subset", None)
    train_df = subset_df(train_df.reset_index(drop=True), train_subset)
    val_df = subset_df(val_df.reset_index(drop=True), test_subset)
    test_df = subset_df(test_df.reset_index(drop=True), test_subset)
    return train_df, val_df, test_df


def iter_isic_splits(cfg: DictConfig, df: pd.DataFrame):
    """Yield (fold_cfg, train_df, val_df, test_df) for every split a run uses: one per CV fold
    (all folds when dataset.cv.fold_index is null), or the single split when CV is off."""
    if not bool(cfg.dataset.get("cv", {}).get("enabled", False)):
        yield (cfg, *_split_single(cfg, df))
        return
    for fold in cv_fold_indices(cfg):
        fold_cfg = with_fold(cfg, fold)
        yield (fold_cfg, *_split_kfold(fold_cfg, df))


def build_isic_pc1_frames(cfg: DictConfig, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Fit PC1 on the training images, project the test images and bin them along PC1."""
    pc1_cfg = cfg.dataset.get("pc1", {})
    data_root = str(cfg.dataset.get("data_root", cfg.data.root))
    pca_size = int(pc1_cfg.get("pca_image_size", 64))
    # PCA depends on the training images, so key the cache on them
    train_key = hashlib.md5(",".join(sorted(train_df["image_id"])).encode()).hexdigest()[:10]
    cache_csv = os.path.join(data_root, f"pc1_scores_{pca_size}px_train{train_key}.csv")

    both = pd.concat([train_df, test_df], ignore_index=True)
    fit_mask = np.arange(len(both)) < len(train_df)
    scores = compute_isic_pc1(both, fit_mask=fit_mask, image_size=pca_size, cache_csv=cache_csv)
    test_df = test_df.reset_index(drop=True).join(scores.iloc[len(train_df):].reset_index(drop=True))

    return build_isic_pc1_slices(
        test_df,
        n_bins=int(pc1_cfg.get("n_bins", 4)),
        bin_by=str(pc1_cfg.get("bin_by", "pc1")),
        binning=str(pc1_cfg.get("binning", "uniform")),
    )


def build_isic_loaders(cfg: DictConfig, distortion_pattern: str = "plain") -> LoaderBundle:
    merged = _read_merged_table(cfg)

    cv_enabled = bool(cfg.dataset.get("cv", {}).get("enabled", False))
    if cv_enabled:
        train_df, val_df, test_df = _split_kfold(cfg, merged)
    else:
        train_df, val_df, test_df = _split_single(cfg, merged)

    pattern = str(distortion_pattern) if str(distortion_pattern) else "plain"

    train_factors = None
    if pattern == "resolution" and bool(cfg.experiment.get("train_on_all_resolutions", False)):
        train_factors = [int(level.factor) for level in cfg.experiment.severity_levels]

    train_loader = _make_loader(train_df, cfg, shuffle=True, train=True, train_downsample_factors=train_factors)
    val_loader = _make_loader(val_df, cfg, shuffle=False)

    subgroup_patterns = {"age", "skin_tone", "hair", "drop", "ink"}

    if pattern == "resolution":
        eval_loaders = {
            str(level.name): _make_loader(test_df, cfg, shuffle=False, downsample_factor=int(level.factor))
            for level in cfg.experiment.severity_levels
        }
        level_names = list(eval_loaders.keys())
    elif pattern in subgroup_patterns or pattern == "pc1":
        if pattern == "pc1":
            subgroup_frames = build_isic_pc1_frames(cfg, train_df, val_df)
        else:
            subgroup_frames = build_isic_subgroup_slices(val_df, pattern)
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


class ISICExperimentAdapter(DatasetExperimentAdapter):
    """ISIC adapter supporting single split and optional stratified k-fold."""

    def build_loaders(self, cfg: DictConfig, distortion_pattern: str) -> LoaderBundle:
        return build_isic_loaders(cfg, distortion_pattern=distortion_pattern)

    def supports_cross_validation(self) -> bool:
        return True
