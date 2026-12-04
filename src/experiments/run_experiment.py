import itertools
import json
import os
import pickle
import random
from pathlib import Path
from typing import Dict, List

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
from src.experiments.tasks import run_ood_subgroup_task, run_uncertainty_decomposition
from src.metrics import AUROC

from src.utils.visualization import trend, entropy

# ── Ambiguity task ─────────────────────────────────────────────────────────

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
    """Plots histograms of each uncertainty type, split by the binary target.

    Per-class uncertainty support is method-dependent (e.g. TTA always collapses
    per-class scores to a scalar per sample, regardless of
    `cfg.dataset.uncertainty_per_class`), so for each uncertainty type the target
    actually used (`targets_2d` vs `targets_1d`) follows that type's own score
    shape rather than a single assumption for the whole task.
    """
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

    # Keep on CPU: uncertainty scores come from numpy, and torchmetrics needs one device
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
    base_train_loader, base_val_loader, eval_loaders, level_names = adapter.build_loaders(
        cfg,
        distortion_pattern=distortion_pattern if not is_amb else "plain",
    )

    dataset_name = str(cfg.dataset.name)
    experiment_name = str(cfg.experiment.name)
    run_id = str(cfg.output.get("run_id", "run"))
    # All outputs (models/results/plots) live under output.root, not the repo
    project_root = Path(str(cfg.output.root))
    # Date comes from Hydra's output dir (results/YYYY-MM-DD/experiment_name)
    run_date = Path(HydraConfig.get().runtime.output_dir).parent.name
    results_root = project_root / "results"

    def _find_existing_result(method_name: str, run_name: str, marker: str):
        """Return existing result dir for this experiment/method/run on today's date, or None."""
        candidate = results_root / run_date / experiment_name / method_name / run_name / marker
        return candidate.parent if candidate.exists() else None

    # Repeat every method num_runs times with seeds seed, seed+1, ... (data splits stay fixed,
    # they are built above with cfg.seed). Results go to <method>/run_<i>/ when num_runs > 1.
    num_runs = int(cfg.get("num_runs", 1))
    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}")

    methods_to_run = _resolve_methods_to_run(cfg)
    comparison_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    auroc_runs: Dict[str, List[Dict[str, float]]] = {}

    def _store_summary(method_name: str, run_name: str, summary) -> None:
        if run_name:
            comparison_summary.setdefault(method_name, {})[run_name] = summary
        else:
            comparison_summary[method_name] = summary

    if isinstance(base_train_loader, dict):
        # Adapter returned one train/val loader per severity level (e.g. MNIST blur) —
        # train a separate model per level instead of the single-model trend flow below.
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

    for run_idx, method_name in itertools.product(range(num_runs), methods_to_run):
        run_name = _run_name(run_idx, num_runs)
        run_seed = int(cfg.seed) + run_idx
        print({"run": run_idx, "seed": run_seed, "method": method_name, "status": "start"})
        set_random_seed(run_seed)

        method_cfg = MethodFactory.load_method_config(cfg, method_name)
        method_cfg.seed = run_seed  # e.g. ensemble seeds its members from config.seed
        method = MethodFactory.create(method_cfg)

        # Experiments that train on different data (e.g. isic_resolution) set model_subdir so they
        # neither load nor overwrite the standard models of this dataset.
        model_subdir = cfg.experiment.get("model_subdir", None)
        model_root = project_root / "models" / dataset_name
        if model_subdir:
            model_root = model_root / str(model_subdir)
        model_dir  = model_root / method_name / run_name
        result_dir = results_root / run_date / experiment_name / method_name / run_name
        plot_dir   = project_root / "plots"  / run_date / experiment_name / method_name / run_name

        # Skip if results exist from today
        _marker_name = "amb_task_performance.json" if is_amb else "uncertainties_summary.json"
        _existing = _find_existing_result(method_name, run_name, _marker_name)
        if _existing is not None:
            print({"run": run_idx, "method": method_name, "status": "skipped (results exist)", "path": str(_existing)})
            if not is_amb:
                with open(_existing / _marker_name) as _f:
                    _store_summary(method_name, run_name, json.load(_f))
            continue
        model_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)
        plot_dir.mkdir(parents=True, exist_ok=True)

        plot_uncertainties: Dict[str, Dict[str, object]] = {}
        model_path = model_dir / f"base_model_{method_cfg.model.name}.pt"

        if model_path.exists():
            method.load_model(str(model_path), train_loader=base_train_loader, val_loader=base_val_loader)
            print({"method": method_name, "model": "loaded", "path": str(model_path)})
        elif bool(cfg.experiment.get("load_pretrained_only", False)):
            raise FileNotFoundError(
                f"{experiment_name} only evaluates saved models, but none was found at {model_path}. "
                f"Train it first with another {dataset_name} experiment (same split and model)."
            )
        else:
            method.train_model(
                base_train_loader,
                base_val_loader,
                epochs=int(method_cfg.experiment.epochs),
                lr=float(method_cfg.experiment.lr),
            )
            method.save_model(str(model_path))
            print({"method": method_name, "model": "trained", "path": str(model_path)})

        # Ambiguity task 
        if is_amb:
            amb_plot_dir = plot_dir / "amb"
            run_ambiguous_uncertainty_task(
                cfg=cfg,
                method=method,
                val_loader=base_val_loader,
                test_loader=list(eval_loaders.values())[0],
                result_dir=result_dir,
                plot_dir=amb_plot_dir,
                num_samples=int(cfg.get("num_samples", -1)),
            )
            _store_summary(method_name, run_name, {})
            continue

        # Measure uncertainty on clean validation set (ID baseline)
        valid_uncertainty_path = result_dir / "valid_uncertainties.pkl"
        if valid_uncertainty_path.exists():
            with open(valid_uncertainty_path, "rb") as f:
                valid_uncertainties = pickle.load(f)
            print({"method": method_name, "split": "val", "uncertainty": "loaded"})
        else:
            valid_uncertainties = method.measure_uncertainty(base_val_loader)
            with open(valid_uncertainty_path, "wb") as f:
                pickle.dump(valid_uncertainties, f)
            print({"method": method_name, "split": "val", "uncertainty": "computed"})

        # Measure uncertainty on each distortion level (OOD)
        ood_uncertainties: Dict[str, dict] = {}
        for level in level_names:
            uncertainty_path = result_dir / f"ood_uncertainty_{level}.pkl"

            if uncertainty_path.exists():
                with open(uncertainty_path, "rb") as f:
                    uncertainty = pickle.load(f)
                print({"method": method_name, "level": level, "uncertainty": "loaded"})
            else:
                uncertainty = method.measure_uncertainty(eval_loaders[level])
                with open(uncertainty_path, "wb") as f:
                    pickle.dump(uncertainty, f)
                print({"method": method_name, "level": level, "uncertainty": "computed"})

            ood_uncertainties[level] = uncertainty
            plot_uncertainties[level] = uncertainty

        uncertainty_keys = ("total_uncertainty", "aleatoric_uncertainty", "epistemic_uncertainty")
        method_summary = {
            level: {k: _nanmean(plot_uncertainties[level][k]) for k in uncertainty_keys}
            for level in level_names
        }

        with open(result_dir / "uncertainties_summary.json", "w", encoding="utf-8") as f:
            json.dump(method_summary, f, indent=2)

        trend_plt = trend(plot_uncertainties)
        trend_plt.tight_layout()
        trend_plt.savefig(plot_dir / "trend.png")
        trend_plt.clf()

        # ── OOD subgroup evaluation ───────────────────────────────────
        _subgroup_patterns = {"by_age", "by_disease_count", "by_gender", 
                              "age", "ink", "drop", "hair", "skin_tone", "pc1",
                              "resolution"}
        if distortion_pattern in _subgroup_patterns:
            run_ood_subgroup_task(
                cfg=cfg,
                method=method,
                eval_loaders=eval_loaders,
                level_names=level_names,
                result_dir=result_dir / "ood_subgroup",
                plot_dir=plot_dir / "ood_subgroup",
            )            
            
        _decomp_uq = None
        if distortion_pattern == "mnist_uncertainty_decomp_blur":
            _decomp_uq = "aleatoric_uncertainty"
        elif distortion_pattern == "mnist_uncertainty_decomp_fracture":
            _decomp_uq = "epistemic_uncertainty"
        if _decomp_uq is not None:
            decomp_perf = run_uncertainty_decomposition(
                cfg=cfg,
                method=method,
                eval_loaders=eval_loaders,
                level_names=level_names,
                expected_uq_type=_decomp_uq,
                result_dir=result_dir / "sensitivity",
                plot_dir=plot_dir / "sensitivity",
            )
            auroc_runs.setdefault(method_name, []).append(
                {k: v for k, v in decomp_perf.items() if k.startswith("auroc_")}
            )


        _store_summary(method_name, run_name, method_summary)
        print({"run": run_idx, "method": method_name, "status": "done"})

    if len(methods_to_run) > 1 or num_runs > 1:
        comparison_path = results_root / run_date / experiment_name / "method_comparison_summary.json"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        with open(comparison_path, "w", encoding="utf-8") as f:
            json.dump(comparison_summary, f, indent=2)
        print({"comparison_summary": str(comparison_path)})

    # ── Cross-method AUROC comparison (mean ± sd over runs) ───────────────
    auroc_summary = {
        m: {k: float(np.nanmean([r.get(k, np.nan) for r in runs])) for k in runs[0]}
        for m, runs in auroc_runs.items()
    }
    auroc_std = {
        m: {k: float(np.nanstd([r.get(k, np.nan) for r in runs], ddof=1)) if len(runs) > 1 else 0.0
            for k in runs[0]}
        for m, runs in auroc_runs.items()
    }
    if auroc_summary:
        cmp_plot_dir  = project_root / "plots"   / run_date / experiment_name / "comparison"
        cmp_result_dir = results_root / run_date / experiment_name
        cmp_plot_dir.mkdir(parents=True, exist_ok=True)
        cmp_result_dir.mkdir(parents=True, exist_ok=True)

        with open(cmp_result_dir / "auroc_summary.json", "w", encoding="utf-8") as f:
            json.dump(auroc_summary, f, indent=2)
        if num_runs > 1:
            with open(cmp_result_dir / "auroc_summary_std.json", "w", encoding="utf-8") as f:
                json.dump(auroc_std, f, indent=2)
            with open(cmp_result_dir / "auroc_summary_runs.json", "w", encoding="utf-8") as f:
                json.dump(auroc_runs, f, indent=2)

        method_names_with_auroc = list(auroc_summary.keys())
        colors = plt.cm.tab10.colors

        # Detect which uq_key was used (same for all methods in a run)
        _sample_keys = list(next(iter(auroc_summary.values())).keys())
        if any("aleatoric_uncertainty" in k for k in _sample_keys):
            _cmp_uq_key = "aleatoric_uncertainty"
        else:
            _cmp_uq_key = "epistemic_uncertainty"

        # Per-level AUROC line plot (one line per method)
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(level_names))
        for i, mname in enumerate(method_names_with_auroc):
            per_level = np.array([auroc_summary[mname].get(f"auroc_{_cmp_uq_key}_{lvl}", np.nan) for lvl in level_names])
            per_level_sd = np.array([auroc_std[mname].get(f"auroc_{_cmp_uq_key}_{lvl}", 0.0) for lvl in level_names])
            ax.plot(x, per_level, marker="o", label=mname, color=colors[i % len(colors)])
            if num_runs > 1:
                ax.fill_between(x, per_level - per_level_sd, per_level + per_level_sd,
                                color=colors[i % len(colors)], alpha=0.15)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="random")
        ax.set_xticks(x)
        ax.set_xticklabels(level_names, rotation=30, ha="right")
        ax.set_ylabel("AUROC  (dominant uncertainty vs not)")
        ax.set_title(f"Per-level AUROC — all methods  [{distortion_pattern}]")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(cmp_plot_dir / "auroc_per_level_comparison.png", bbox_inches="tight")
        plt.close(fig)

        # Mean AUROC bar chart
        mean_aurocs = [auroc_summary[m].get("auroc_mean", float("nan")) for m in method_names_with_auroc]
        sd_aurocs = [auroc_std[m].get("auroc_mean", 0.0) for m in method_names_with_auroc]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(np.arange(len(method_names_with_auroc)), mean_aurocs,
               yerr=sd_aurocs if num_runs > 1 else None, capsize=4,
               color=[colors[i % len(colors)] for i in range(len(method_names_with_auroc))])
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="random")
        ax.set_xticks(np.arange(len(method_names_with_auroc)))
        ax.set_xticklabels(method_names_with_auroc, rotation=30, ha="right")
        ax.set_ylabel("Mean AUROC")
        ax.set_title(f"Mean AUROC across levels — all methods  [{distortion_pattern}]")
        ax.set_ylim(0, 1.05)
        ax.legend()
        plt.tight_layout()
        fig.savefig(cmp_plot_dir / "auroc_mean_comparison.png", bbox_inches="tight")
        plt.close(fig)
        print({"auroc_comparison": str(cmp_plot_dir)})

    print({"status": "done", "methods": methods_to_run, "num_runs": num_runs, "levels": level_names, "output_dir": str(results_root)})


if __name__ == "__main__":
    main()

    