import itertools
import json
import os
import pickle
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
from torch.utils.data import ConcatDataset, DataLoader, Subset

from src.methods.method_factory import MethodFactory
from src.experiments.datasets import get_dataset_adapter
from src.experiments.datasets.base import cv_fold_indices, with_fold
from src.experiments.tasks import run_ood_subgroup_task
from src.metrics import AUROC

# Ambiguity task 

def _concat_uncertainty_key(results: list, key: str) -> np.ndarray:
    return torch.cat(
        [r[key].detach() for r in results],
        dim=0,
    ).cpu().numpy()


def _plot_amb_distributions(
    results: list,
    targets_2d: torch.Tensor,
    targets_1d: torch.Tensor,
    plot_dir: Path,
    prefix: str,
):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for idx, ut in enumerate([
        "total_uncertainty",
        "aleatoric_uncertainty",
        "epistemic_uncertainty",
    ]):
        scores = _concat_uncertainty_key(results, ut)
        targets = targets_2d if scores.ndim > 1 else targets_1d
        targets_np = targets.detach().cpu().numpy()

        axes[idx].hist(
            scores[targets_np == 0],
            label="Clear",
            bins=50,
            alpha=0.5,
        )
        axes[idx].hist(
            scores[targets_np == 1],
            label="Ambiguous",
            bins=50,
            alpha=0.5,
        )

        axes[idx].set_xlabel("Score")
        axes[idx].set_ylabel("Count")
        axes[idx].legend()
        axes[idx].set_title(ut)

    plt.tight_layout()

    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / f"{prefix}_uncertainty_distributions.png")
    plt.close(fig)


def _eval_amb_detection(
    cfg,
    results: list,
    targets_2d: torch.Tensor,
    targets_1d: torch.Tensor,
    performance: dict,
    prefix: str,
    metric_task: str,
    auroc_uncertainty_key: str,
) -> dict:
    """Computes clear/ambiguous distribution stats for every uncertainty type, plus
    a single AUROC for the task's designated uncertainty type.

    """
    for ut in ["total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty"]:
        scores = _concat_uncertainty_key(results, ut)
        targets_np = (targets_2d if scores.ndim > 1 else targets_1d).detach().cpu().numpy()
        m_clear = float(np.mean(scores[targets_np == 0]))
        m_amb = float(np.mean(scores[targets_np == 1]))
        std_clear = float(np.std(scores[targets_np == 0]))
        std_amb = float(np.std(scores[targets_np == 1]))
        performance[f"{prefix}_dist_{ut}"] = [m_clear, m_amb]
        performance[f"{prefix}_dist_{ut}_std"] = [std_clear, std_amb]
        print(f"  {ut}: clear_mean={m_clear:.4f}  amb_mean={m_amb:.4f}")

    scores = _concat_uncertainty_key(results, auroc_uncertainty_key)
    targets = targets_2d if scores.ndim > 1 else targets_1d
    targets_np = targets.detach().cpu().numpy()
    if len(np.unique(targets_np)) > 1:
        scores_t = torch.as_tensor(scores, dtype=torch.float32)
        auroc_metric = AUROC(cfg, metric_task, num_classes=2)
        auroc = float(auroc_metric.evaluate(scores_t, targets.long()))
    else:
        auroc = float("nan")
    performance[f"{prefix}_auroc_{auroc_uncertainty_key}"] = auroc
    print(f"  AUROC ({auroc_uncertainty_key}): {auroc:.4f}")
    return performance


def run_ambiguous_uncertainty_task(
    cfg,
    method,
    val_loader: DataLoader,
    test_loader: DataLoader,
    result_dir: Path,
    plot_dir: Path,
    num_samples: int = -1,
) -> Dict[str, object]:
    """Tests whether uncertainty is higher for inherently ambiguous images.

    Enables negative_label=True on val/test datasets so ambiguous samples
    return label==-1, then evaluates AUROC for each uncertainty type.
    """
    performance: dict = {}

    val_ds = val_loader.dataset
    test_ds = test_loader.dataset
    val_ds.negative_label = True
    test_ds.negative_label = True

    if num_samples and num_samples > 0:
        val_ds = Subset(val_ds, range(min(num_samples, len(val_ds))))
        test_ds = Subset(test_ds, range(min(num_samples, len(test_ds))))

    combined_ds = ConcatDataset([val_ds, test_ds])
    combined_loader = DataLoader(
        combined_ds,
        batch_size=test_loader.batch_size,
        shuffle=False,
        num_workers=getattr(test_loader, "num_workers", 0),
    )
    print(f"Ambiguity task: {len(val_ds)} val + {len(test_ds)} test = {len(combined_ds)} total")

    result_dir.mkdir(parents=True, exist_ok=True)
    cache_path = result_dir / "amb_task_results.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            results = pickle.load(f)
        print("Loaded cached amb_task results.")
    else:
        results = [method.measure_uncertainty(combined_loader)]
        with open(cache_path, "wb") as f:
            pickle.dump(results, f)

    all_predictions = torch.cat([r["predictions"] for r in results], dim=0).detach().cpu()
    all_targets = torch.cat([r["ground_truth"] for r in results], dim=0).detach().cpu()

    amb_2d = (all_targets == -1).long()
    amb_any = amb_2d.any(dim=-1).long()
    n_amb = int(amb_any.sum().item())
    n_clear = int((amb_any == 0).sum().item())
    print(f"Ambiguous: {n_amb}  Clear: {n_clear}")

    if n_amb == 0:
        print(
            "WARNING: No ambiguous samples found (amb_targets all 0).  "
        )
        for ut in ["total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty"]:
            performance[f"amb_dist_{ut}"] = [float("nan"), float("nan")]
            performance[f"amb_dist_{ut}_std"] = [float("nan"), float("nan")]
            print(f"  {ut}: clear_mean=nan  amb_mean=nan  (no ambiguous samples)")
        performance["amb_auroc_aleatoric_uncertainty"] = float("nan")
        print("  AUROC (aleatoric_uncertainty): nan  (no ambiguous samples)")
    else:
        _plot_amb_distributions(results, amb_2d, amb_any, plot_dir, prefix="amb")
        # Ambiguity detection AUROC is evaluated on aleatoric uncertainty
        performance = _eval_amb_detection(
            cfg, results, amb_2d, amb_any, performance, prefix="amb",
            metric_task="ood", auroc_uncertainty_key="aleatoric_uncertainty",
        )

    miscls_2d = ((all_predictions > 0.5) != (all_targets == 1)).long()
    miscls_any = miscls_2d.any(dim=-1).long()
    print(f"Misclassification: {int(miscls_any.sum().item())} / {len(all_targets)}")
    _plot_amb_distributions(results, miscls_2d, miscls_any, plot_dir, prefix="miscls")

    # Misclassification detection AUROC is evaluated on total uncertainty
    performance = _eval_amb_detection(
        cfg, results, miscls_2d, miscls_any, performance, prefix="miscls",
        metric_task="misclassify", auroc_uncertainty_key="total_uncertainty",
    )

    with open(result_dir / "amb_task_performance.json", "w") as f:
        json.dump(performance, f, indent=4)
    print(f"Saved amb_task results to {result_dir / 'amb_task_performance.json'}")

    val_ds.negative_label = False
    test_ds.negative_label = False
    return performance


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_methods_to_run(cfg: DictConfig) -> List[str]:
    methods_cfg = cfg.get("methods_to_run", [])
    available_methods = MethodFactory.get_available_methods()
    all_methods_tokens = {"all_methods", "all"}

    if isinstance(methods_cfg, str):
        raw = methods_cfg.strip()
        if raw.lower() in all_methods_tokens:
            methods = list(available_methods)
        else:
            methods = [m.strip().lower() for m in raw.split(",") if m.strip()]
    else:
        methods = [str(m).strip().lower() for m in methods_cfg]

    if any(m in all_methods_tokens for m in methods):
        methods = list(available_methods)

    if not methods:
        default_method = str(cfg.method.name).strip().lower()
        if default_method in all_methods_tokens:
            methods = list(available_methods)
        else:
            methods = [default_method]

    unique_methods: List[str] = []
    for method_name in methods:
        if method_name not in unique_methods:
            unique_methods.append(method_name)

    available_methods_set = set(available_methods)
    unknown_methods = [m for m in unique_methods if m not in available_methods_set]
    if unknown_methods:
        raise ValueError(
            f"Unknown method(s): {unknown_methods}. Available methods: {sorted(available_methods_set)}"
        )

    return unique_methods


def _run_name(run_idx: int, num_runs: int) -> str:
    """Sub-directory for one repetition. Empty for a single run so the original layout is kept."""
    return f"run_{run_idx}" if num_runs > 1 else ""


def _nanmean(v) -> float:
    """Mean that ignores NaNs (DDU sets aleatoric uncertainty to NaN for samples it flags as OOD)."""
    arr = v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def _run_per_level_experiments(
    cfg: DictConfig,
    dataset_name: str,
    experiment_name: str,
    project_root: Path,
    run_date: str,
    results_root: Path,
    methods_to_run: List[str],
    train_loaders: Dict[str, DataLoader],
    val_loaders: Dict[str, DataLoader],
    num_runs: int = 1,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Train one model per severity level (matching old Uncertainty_Benchmark
    load_aleatoric_data3): each level gets its own full train/val set and is
    evaluated only against its own matching val set."""
    comparison_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    uncertainty_keys = ("total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty")

    for run_idx, (level_name, train_loader) in itertools.product(range(num_runs), train_loaders.items()):
        val_loader = val_loaders[level_name]
        run_name = _run_name(run_idx, num_runs)
        run_seed = int(cfg.seed) + run_idx
        run_summary = comparison_summary.setdefault(run_name, {}) if run_name else comparison_summary
        run_summary[level_name] = {}

        for method_name in methods_to_run:
            print({"run": run_idx, "seed": run_seed, "level": level_name, "method": method_name, "status": "start"})
            set_random_seed(run_seed)

            method_cfg = MethodFactory.load_method_config(cfg, method_name)
            method_cfg.seed = run_seed
            method = MethodFactory.create(method_cfg)

            model_dir  = project_root / "models" / dataset_name / method_name / run_name / level_name
            result_dir = results_root / run_date / experiment_name / method_name / run_name / level_name
            plot_dir   = project_root / "plots"  / run_date / experiment_name / method_name / run_name / level_name

            summary_path = result_dir / "uncertainties_summary.json"
            if summary_path.exists():
                with open(summary_path) as f:
                    run_summary[level_name][method_name] = json.load(f)
                print({"level": level_name, "method": method_name, "status": "skipped (results exist)"})
                continue

            model_dir.mkdir(parents=True, exist_ok=True)
            result_dir.mkdir(parents=True, exist_ok=True)
            plot_dir.mkdir(parents=True, exist_ok=True)

            model_path = model_dir / f"base_model_{method_cfg.model.name}.pt"
            if model_path.exists():
                method.load_model(str(model_path), train_loader=train_loader, val_loader=val_loader)
                print({"level": level_name, "method": method_name, "model": "loaded"})
            else:
                method.train_model(
                    train_loader,
                    val_loader,
                    epochs=int(method_cfg.experiment.epochs),
                    lr=float(method_cfg.experiment.lr),
                )
                method.save_model(str(model_path))
                print({"level": level_name, "method": method_name, "model": "trained"})

            uncertainty = method.measure_uncertainty(val_loader)
            with open(result_dir / "val_uncertainties.pkl", "wb") as f:
                pickle.dump(uncertainty, f)

            summary = {k: _nanmean(uncertainty[k]) for k in uncertainty_keys}
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            run_summary[level_name][method_name] = summary
            print({"level": level_name, "method": method_name, "status": "done"})

    comparison_path = results_root / run_date / experiment_name / "level_method_comparison_summary.json"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, indent=2)
    print({"level_comparison_summary": str(comparison_path)})

    return comparison_summary



_UNCERTAINTY_KEYS = ("total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty")
_SUBGROUP_PATTERNS = {"by_age", "by_disease_count", "by_gender",
                      "age", "ink", "drop", "hair", "skin_tone",
                      "resolution"}


def _load_pkl(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_pkl(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _evaluate_method(
    cfg: DictConfig,
    method_name: str,
    run_seed: int,
    bundle,
    model_dir: Path,
    result_dir: Path,
    plot_dir: Path,
    distortion_pattern: str,
) -> Optional[dict]:
    """Train (or load) one method on one data split and measure its uncertainties on every level.
    Returns the per-level summary (None for the ambiguity task). Does nothing but load the summary
    when this split's results already exist."""
    train_loader, val_loader, eval_loaders, level_names = bundle
    is_amb = distortion_pattern == "amb"
    dataset_name = str(cfg.dataset.name)
    experiment_name = str(cfg.experiment.name)

    marker = result_dir / ("amb_task_performance.json" if is_amb else "uncertainties_summary.json")
    if marker.exists():
        print({"method": method_name, "status": "skipped (results exist)", "path": str(result_dir)})
        if is_amb:
            return None
        with open(marker) as f:
            return json.load(f)

    set_random_seed(run_seed)
    method_cfg = MethodFactory.load_method_config(cfg, method_name)
    method_cfg.seed = run_seed
    method = MethodFactory.create(method_cfg)

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"base_model_{method_cfg.model.name}.pt"

    if model_path.exists():
        method.load_model(str(model_path), train_loader=train_loader, val_loader=val_loader)
        print({"method": method_name, "model": "loaded", "path": str(model_path)})
    elif bool(cfg.experiment.get("load_pretrained_only", False)):
        raise FileNotFoundError(
            f"{experiment_name} only evaluates saved models, but none was found at {model_path}. "
            f"Train it first with another {dataset_name} experiment (same split and model)."
        )
    else:
        method.train_model(
            train_loader,
            val_loader,
            epochs=int(method_cfg.experiment.epochs),
            lr=float(method_cfg.experiment.lr),
        )
        method.save_model(str(model_path))
        print({"method": method_name, "model": "trained", "path": str(model_path)})

    # Ambiguity task
    if is_amb:
        run_ambiguous_uncertainty_task(
            cfg=cfg,
            method=method,
            val_loader=val_loader,
            test_loader=list(eval_loaders.values())[0],
            result_dir=result_dir,
            plot_dir=plot_dir / "amb",
            num_samples=int(cfg.get("num_samples", -1)),
        )
        return None

    # Measure uncertainty on clean validation set (ID baseline)
    valid_uncertainty_path = result_dir / "valid_uncertainties.pkl"
    if valid_uncertainty_path.exists():
        print({"method": method_name, "split": "val", "uncertainty": "loaded"})
    else:
        _save_pkl(method.measure_uncertainty(val_loader), valid_uncertainty_path)
        print({"method": method_name, "split": "val", "uncertainty": "computed"})

    # Measure uncertainty on each distortion level (OOD)
    ood_uncertainties: Dict[str, dict] = {}
    for level in level_names:
        uncertainty_path = result_dir / f"ood_uncertainty_{level}.pkl"
        if uncertainty_path.exists():
            uncertainty = _load_pkl(uncertainty_path)
            print({"method": method_name, "level": level, "uncertainty": "loaded"})
        else:
            uncertainty = method.measure_uncertainty(eval_loaders[level])
            _save_pkl(uncertainty, uncertainty_path)
            print({"method": method_name, "level": level, "uncertainty": "computed"})
        ood_uncertainties[level] = uncertainty

    method_summary = {
        level: {k: _nanmean(ood_uncertainties[level][k]) for k in _UNCERTAINTY_KEYS}
        for level in level_names
    }

    # OOD subgroup evaluation
    if distortion_pattern in _SUBGROUP_PATTERNS:
        run_ood_subgroup_task(
            cfg=cfg,
            method=method,
            eval_loaders=eval_loaders,
            level_names=level_names,
            result_dir=result_dir / "ood_subgroup",
        )

    # Written last: its presence marks this split as finished
    with open(marker, "w", encoding="utf-8") as f:
        json.dump(method_summary, f, indent=2)
    return method_summary


def _mean_sd(values: list):
    """Mean and sample sd over folds of numbers (or equal-length lists of numbers), NaNs ignored."""
    arr = np.asarray(values, dtype=float)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
    return mean.tolist(), np.nan_to_num(sd).tolist()


def _average_dicts(dicts: List[dict]) -> dict:
    """Average JSON results of several folds key by key: every number (or list of numbers) becomes
    the mean over the folds that have it, with the sd across folds under '<key>_fold_sd'.
    Nested dicts are averaged recursively; anything else is taken from the first fold."""
    out = {}
    for key in dict.fromkeys(k for d in dicts for k in d):
        vals = [d[key] for d in dicts if key in d]
        if all(isinstance(v, dict) for v in vals):
            out[key] = _average_dicts(vals)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals) or all(
            isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)
            and len(v) == len(vals[0]) for v in vals
        ):
            out[key], out[f"{key}_fold_sd"] = _mean_sd(vals)
        else:
            out[key] = vals[0]
    return out


def _average_folds(result_dir: Path, folds: List[int]) -> dict:
    """Average the per-fold results in result_dir/fold_<k>/ (each fold's metrics computed on its own
    held-out fold) into result_dir: uncertainties_summary.json and ood_subgroup/
    ood_subgroup_performance.json hold the mean over folds and the sd across folds ('<key>_fold_sd').
    The per-sample pickles stay in the fold dirs; the plots treat every fold as one run."""
    fold_dirs = [result_dir / f"fold_{k}" for k in folds]

    def load_json(path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    subgroup = [r for r in (load_json(d / "ood_subgroup" / "ood_subgroup_performance.json") for d in fold_dirs) if r]
    if subgroup:
        (result_dir / "ood_subgroup").mkdir(parents=True, exist_ok=True)
        with open(result_dir / "ood_subgroup" / "ood_subgroup_performance.json", "w", encoding="utf-8") as f:
            json.dump(_average_dicts(subgroup), f, indent=4)

    summaries = [r for r in (load_json(d / "uncertainties_summary.json") for d in fold_dirs) if r]
    method_summary = _average_dicts(summaries)
    with open(result_dir / "folds.json", "w", encoding="utf-8") as f:
        json.dump({"folds": list(folds), "aggregation": "mean over folds"}, f)
    # Written last: its presence marks the whole CV run as finished
    with open(result_dir / "uncertainties_summary.json", "w", encoding="utf-8") as f:
        json.dump(method_summary, f, indent=2)
    print({"averaged_folds": list(folds), "path": str(result_dir)})
    return method_summary


@hydra.main(config_path="../../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    print("Configuration loaded:")
    print(OmegaConf.to_yaml(cfg))

    set_random_seed(int(cfg.seed))

    os.makedirs(cfg.data.root, exist_ok=True)

    if "distortion_pattern" not in cfg.experiment:
        raise ValueError("cfg.experiment.distortion_pattern must be set explicitly.")
    distortion_pattern = str(cfg.experiment.distortion_pattern)

    # The ambiguity task uses its own loader logic; for other patterns build normally.
    is_amb = (distortion_pattern == "amb")

    adapter = get_dataset_adapter(cfg)
    loader_pattern = distortion_pattern if not is_amb else "plain"

    # Cross-validation: one model per fold, results averaged over the folds (see _average_folds).
    # folds is None for datasets/configs without CV: one split, the old flat layout.
    cv_enabled = bool(cfg.dataset.get("cv", {}).get("enabled", False))
    folds: Optional[List[int]] = (
        cv_fold_indices(cfg) if cv_enabled and adapter.supports_cross_validation() else None
    )
    if folds is None:
        fold_cfgs = {None: cfg}
    else:
        if is_amb:
            raise NotImplementedError("The ambiguity task does not support cross-validation.")
        fold_cfgs = {k: with_fold(cfg, k) for k in folds}
        print({"cross_validation": {"folds": folds, "n_splits": int(cfg.dataset.cv.n_splits)}})
    bundles = {k: adapter.build_loaders(fold_cfg, distortion_pattern=loader_pattern)
               for k, fold_cfg in fold_cfgs.items()}
    base_train_loader, base_val_loader, _, _ = next(iter(bundles.values()))

    dataset_name = str(cfg.dataset.name)
    experiment_name = str(cfg.experiment.name)
    project_root = Path(str(cfg.output.root))
    # Date comes from Hydra's output dir (results/YYYY-MM-DD/experiment_name)
    run_date = Path(HydraConfig.get().runtime.output_dir).parent.name
    results_root = project_root / "results"

    # Repeat every method num_runs times with seeds seed, seed+1, ... (data splits stay fixed,
    # they are built above with cfg.seed). Results go to <method>/run_<i>/ when num_runs > 1.
    num_runs = int(cfg.get("num_runs", 1))
    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}")

    methods_to_run = _resolve_methods_to_run(cfg)
    comparison_summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    def _store_summary(method_name: str, run_name: str, summary) -> None:
        if run_name:
            comparison_summary.setdefault(method_name, {})[run_name] = summary
        else:
            comparison_summary[method_name] = summary

    if isinstance(base_train_loader, dict):
        # Adapter returned one train/val loader per severity level (e.g. MNIST blur) —
        # train a separate model per level instead of the single-model flow below.
        if folds is not None:
            raise NotImplementedError("Per-level training does not support cross-validation.")
        _run_per_level_experiments(
            cfg=cfg,
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            project_root=project_root,
            run_date=run_date,
            results_root=results_root,
            methods_to_run=methods_to_run,
            train_loaders=base_train_loader,
            val_loaders=base_val_loader,
            num_runs=num_runs,
        )
        return

    # Experiments that train on different data (e.g. isic_resolution) set model_subdir so they
    # neither load nor overwrite the standard models of this dataset.
    model_subdir = cfg.experiment.get("model_subdir", None)
    model_root = project_root / "models" / dataset_name
    if model_subdir:
        model_root = model_root / str(model_subdir)

    for run_idx, method_name in itertools.product(range(num_runs), methods_to_run):
        run_name = _run_name(run_idx, num_runs)
        run_seed = int(cfg.seed) + run_idx
        print({"run": run_idx, "seed": run_seed, "method": method_name, "status": "start"})

        model_dir  = model_root / method_name / run_name
        result_dir = results_root / run_date / experiment_name / method_name / run_name
        plot_dir   = project_root / "plots"  / run_date / experiment_name / method_name / run_name

        if folds is None:
            summary = _evaluate_method(
                cfg, method_name, run_seed, bundles[None],
                model_dir, result_dir, plot_dir, distortion_pattern,
            )
        elif (result_dir / "uncertainties_summary.json").exists():
            print({"run": run_idx, "method": method_name, "status": "skipped (fold-averaged results exist)"})
            with open(result_dir / "uncertainties_summary.json") as f:
                summary = json.load(f)
        else:
            # One model per fold: models/<dataset>/<method>/[run_i/]fold_<k>/, results likewise
            for k in folds:
                fold_name = f"fold_{k}"
                print({"run": run_idx, "method": method_name, "fold": k, "status": "start"})
                _evaluate_method(
                    fold_cfgs[k], method_name, run_seed, bundles[k],
                    model_dir / fold_name, result_dir / fold_name, plot_dir / fold_name,
                    distortion_pattern,
                )
            summary = _average_folds(result_dir, folds)

        _store_summary(method_name, run_name, summary if summary is not None else {})
        print({"run": run_idx, "method": method_name, "status": "done"})


    if len(methods_to_run) > 1 or num_runs > 1:
        comparison_path = results_root / run_date / experiment_name / "method_comparison_summary.json"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        with open(comparison_path, "w", encoding="utf-8") as f:
            json.dump(comparison_summary, f, indent=2)
        print({"comparison_summary": str(comparison_path)})

if __name__ == "__main__":
    main()

    