"""Evaluation tasks for OOD subgroup experiments.

Contains:
  - run_ood_subgroup_task: age / disease-count / gender subgroup OOD evaluation
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.metrics import AUROC

# ── Shared constants ──────────────────────────────────────────────────────

_OOD_UNCERTAINTY_KEYS = ("total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty")


def _to_numpy(v) -> np.ndarray:
    arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    return arr.mean(axis=-1) if arr.ndim == 2 else arr



def _concat_tensor_key(uncertainty_dict: dict, key: str) -> np.ndarray:
    v = uncertainty_dict[key]
    arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    # collapse per-class dim → scalar score per sample
    return arr.mean(axis=-1) if arr.ndim == 2 else arr


def _finite_scores(arr) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return arr[np.isfinite(arr)]


def _safe_mean(arr) -> float:
    arr = _finite_scores(arr)
    return float(np.mean(arr)) if arr.size else float("nan")


def _safe_std(arr) -> float:
    arr = _finite_scores(arr)
    return float(np.std(arr)) if arr.size else float("nan")


def _finite_binary_auroc(labels, scores) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(scores)
    labels = labels[mask]
    scores = scores[mask]
    if scores.size == 0 or len(np.unique(labels)) <= 1:
        return float("nan")
    return float(roc_auc_score(labels, scores))


# ── OOD subgroup task 

def run_ood_subgroup_task(
    cfg,
    method,
    eval_loaders: Dict[str, DataLoader],
    level_names: List[str],
    result_dir: Path,
) -> Dict[str, object]:
    """OOD detection evaluation for subgroup-split experiments (by_age, by_disease_count).

    Runs inference on each subgroup loader, treats the first subgroup as ID and
    all others as OOD, then computes:
      - Per-subgroup classification metrics (AUROC per class for multilabel)
      - OOD-detection AUROC for each uncertainty type (total / aleatoric / epistemic)
      - Uncertainty histograms (ID vs each OOD group)
      - ROC curves
      - Mean ± variance line plot across groups (for exactly 3 groups)
      - Misclassification detection AUROC
    Results are saved to JSON; plots are saved under *plot_dir*.
    """
    performance: dict = {}
    result_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # inference per subgroup 
    group_uncertainties: Dict[str, dict] = {}
    for name in level_names:
        cache = result_dir / f"ood_subgroup_{name}.pkl"
        if cache.exists():
            with open(cache, "rb") as f:
                group_uncertainties[name] = pickle.load(f)
            print(f"  Loaded cached uncertainty for subgroup '{name}'")
        else:
            group_uncertainties[name] = method.measure_uncertainty(eval_loaders[name])
            with open(cache, "wb") as f:
                pickle.dump(group_uncertainties[name], f)
            print(f"  Computed uncertainty for subgroup '{name}'")

    id_name = level_names[0]
    ood_names = level_names[1:]

    # ── 2. Per-subgroup classification AUROC ──────────────────────────
    for name in level_names:
        u = group_uncertainties[name]
        preds = u["predictions"]
        gt = u["ground_truth"]
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(gt, torch.Tensor):
            gt = gt.detach().cpu().numpy()
        try:
            if preds.ndim == 2 and gt.ndim == 2:
                # multilabel: mean per-class AUROC
                aucs = []
                for c in range(preds.shape[1]):
                    if len(np.unique(gt[:, c])) > 1:
                        aucs.append(roc_auc_score(gt[:, c], preds[:, c]))
                if aucs:
                    performance[f"classification_{name}_auroc"] = float(np.mean(aucs))
            elif preds.ndim == 2 and gt.ndim == 1:
                # single-label multiclass: preds are class probabilities
                present = np.unique(gt)
                if len(present) > 1:
                    p = preds[:, present]
                    p = p / p.sum(axis=1, keepdims=True)
                    performance[f"classification_{name}_auroc"] = float(
                        roc_auc_score(gt, p, multi_class="ovr", labels=present)
                    )
            else:
                if len(np.unique(gt)) > 1:
                    performance[f"classification_{name}_auroc"] = float(roc_auc_score(gt, preds))
        except Exception as e:
            print(f"  Classification AUROC for '{name}' failed: {e}")

    # ── 3. Build concatenated arrays for OOD detection ─────────────────
    # label: 0 = ID, 1..N = OOD groups
    id_arrays = {k: _concat_tensor_key(group_uncertainties[id_name], k) for k in _OOD_UNCERTAINTY_KEYS}
    ood_arrays_list = [
        {k: _concat_tensor_key(group_uncertainties[n], k) for k in _OOD_UNCERTAINTY_KEYS}
        for n in ood_names
    ]

    # ── 4. Uncertainty mean / std per group ────────────────────────────
    for ut in _OOD_UNCERTAINTY_KEYS:
        m_id = _safe_mean(id_arrays[ut])
        m_oods = [_safe_mean(ood_arrays_list[i][ut]) for i in range(len(ood_names))]
        std_id = _safe_std(id_arrays[ut])
        std_oods = [_safe_std(ood_arrays_list[i][ut]) for i in range(len(ood_names))]
        performance[f"ood_dist_{ut}"] = [m_id] + m_oods
        performance[f"ood_dist_{ut}_std"] = [std_id] + std_oods


    # ── 5. OOD detection AUROC ─────────────────────────────────────────
    # ID vs all OOD groups combined
    all_ood_arrays = {
        ut: np.concatenate([_finite_scores(ood_arrays_list[i][ut]) for i in range(len(ood_names))])
        for ut in _OOD_UNCERTAINTY_KEYS
    }
    for ut in _OOD_UNCERTAINTY_KEYS:
        id_s = _finite_scores(id_arrays[ut])
        ood_s = all_ood_arrays[ut]
        auroc = _finite_binary_auroc(
            np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))]),
            np.concatenate([id_s, ood_s]),
        )
        performance[f"ood_auroc_{ut}"] = auroc
        print(f"  OOD AUROC ({ut}): {auroc:.4f}")

    # ── 8. Misclassification detection (ID group only) ─────────────────
    uncertainty_id = group_uncertainties[id_name]
    predictions_id = uncertainty_id["predictions"]
    gt_id = uncertainty_id["ground_truth"]

    if isinstance(predictions_id, torch.Tensor):
        predictions_id = predictions_id.detach().cpu().numpy()

    if isinstance(gt_id, torch.Tensor):
        gt_id = gt_id.detach().cpu().numpy()

    if gt_id is not None and predictions_id is not None:
        total_uncertainty = uncertainty_id["total_uncertainty"]
        if not isinstance(total_uncertainty, torch.Tensor):
            total_uncertainty = torch.as_tensor(total_uncertainty)
        total_uncertainty = total_uncertainty.detach().cpu()

        if predictions_id.ndim == 2 and gt_id.ndim == 2:
            # multilabel
            miscls = (predictions_id > 0.5) != gt_id.astype(bool)
            if total_uncertainty.ndim == 1:
                miscls = miscls.any(axis=-1)
        elif predictions_id.ndim == 2 and gt_id.ndim == 1:
            # single-label multiclass: compare predicted class index with gt
            miscls = (predictions_id.argmax(axis=-1) != gt_id)
        else:
            miscls = (predictions_id > 0.5) != gt_id.astype(bool)
        miscls = miscls.astype(int)

        if len(np.unique(miscls)) > 1:
            auroc_metric = AUROC(cfg, "misclassify", num_classes=2)
            auroc = float(auroc_metric.evaluate(total_uncertainty.float(), torch.as_tensor(miscls).long()))
        else:
            auroc = float("nan")
        performance["miscls_auroc_total_uncertainty"] = auroc
        print(f"  Misclassification AUROC (total_uncertainty): {auroc:.4f}")

    with open(result_dir / "ood_subgroup_performance.json", "w") as f:
        json.dump(performance, f, indent=4)
    print(f"  Saved OOD subgroup results → {result_dir / 'ood_subgroup_performance.json'}")
    return performance