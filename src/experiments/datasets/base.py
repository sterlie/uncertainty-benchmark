from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader


LoaderBundle = Tuple[DataLoader, DataLoader, Dict[str, DataLoader], list[str]]


def cv_fold_indices(cfg: DictConfig) -> List[int]:
    """Folds to run when dataset.cv.enabled: [fold_index] when it is set, else every fold 0..n_splits-1."""
    cv_cfg = cfg.dataset.get("cv", None) or {}
    n_splits = int(cv_cfg.get("n_splits", 5))
    fold_index = cv_cfg.get("fold_index", None)
    if fold_index is None:
        return list(range(n_splits))
    fold_index = int(fold_index)
    if fold_index < 0 or fold_index >= n_splits:
        raise ValueError(f"dataset.cv.fold_index={fold_index} must be in [0, {n_splits - 1}]")
    return [fold_index]


def with_fold(cfg: DictConfig, fold: int) -> DictConfig:
    """Copy of cfg with dataset.cv.fold_index set to *fold*."""
    fold_cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.dataset.cv.fold_index = int(fold)
    return fold_cfg


def subset_df(df, subset_size):
    """Return the first *subset_size* rows of *df*, or all rows when *subset_size* is None."""
    if subset_size is None:
        return df
    n = min(int(subset_size), len(df))
    return df.iloc[:n].reset_index(drop=True)


class DatasetExperimentAdapter(ABC):
    """Dataset adapter used by experiment runners to build train/eval loaders."""

    @abstractmethod
    def build_loaders(self, cfg: DictConfig, distortion_pattern: str) -> LoaderBundle:
        """Return (train_loader, val_loader, eval_loaders, level_names)."""

    def supports_cross_validation(self) -> bool:
        """Whether this dataset adapter can emit CV folds in future extensions."""
        return False
