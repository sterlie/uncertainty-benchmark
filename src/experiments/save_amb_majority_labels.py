"""Backfill amb_majority_labels.npy for ambiguity results that were made before the ambiguity
task saved them. Builds only the val + test datasets (no model, no GPU), checks that their
order matches the saved amb_task_results.pkl, and writes the labels next to each method's results.

Use the same overrides as the original run plus the date of its results, e.g.:

    uq/bin/python -m src.experiments.save_amb_majority_labels \
        dataset=vin experiment=vin_amb model=DenseNet optimizer=adam +amb_date=2026-10-30
"""
import io
import pickle
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset

from src.experiments.datasets import get_dataset_adapter
from src.experiments.run_experiment import _majority_vote_labels, _raw_labels


class _CPUUnpickler(pickle.Unpickler):
    """Loads pickles with CUDA tensors on a CPU-only node."""
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _raw(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "numpy") else x)


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if "amb_date" not in cfg:
        raise ValueError("Pass the date folder of the results, e.g. +amb_date=2026-10-30")
    exp_dir = Path(str(cfg.output.root)) / "results" / str(cfg.amb_date) / str(cfg.experiment.name)

    _, val_loader, eval_loaders, _ = get_dataset_adapter(cfg).build_loaders(cfg, distortion_pattern="plain")
    combined = ConcatDataset([val_loader.dataset, list(eval_loaders.values())[0].dataset])
    majority = _majority_vote_labels(combined)
    # the -1 (ambiguous) labels the ambiguity task saw: raw == 1 -> 1, raw == 0 -> 0, else -1
    raw = _raw_labels(combined)
    expected_gt = np.where(raw >= 1, 1.0, np.where(raw != 0, -1.0, 0.0))

    pkls = sorted(exp_dir.glob("**/amb_task_results.pkl"))
    if not pkls:
        raise FileNotFoundError(f"No amb_task_results.pkl under {exp_dir}")
    for p in pkls:
        with open(p, "rb") as f:
            res = _CPUUnpickler(f).load()
        gt = np.concatenate([_raw(r["ground_truth"]) for r in res], axis=0)
        if gt.shape != expected_gt.shape or not np.array_equal(gt, expected_gt):
            print(f"!! {p.parent}: dataset order/size does not match the saved results "
                  f"({gt.shape} vs {expected_gt.shape}), skipped. Check the overrides.")
            continue
        np.save(p.parent / "amb_majority_labels.npy", majority)
        print(f"Saved → {p.parent / 'amb_majority_labels.npy'}")


if __name__ == "__main__":
    main()
