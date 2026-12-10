import io, json, pickle, warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from src.datasets.isic import build_isic_subgroup_slices
from src.experiments.datasets.isic_adapter import (
    _read_merged_table,
    build_isic_pc1_frames,
    iter_isic_splits,
)


class _CPUUnpickler(pickle.Unpickler):
    """Unpickler that remaps CUDA tensors to CPU."""
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
        return super().find_class(module, name)


def load_pkl(path):
    with open(path, 'rb') as f:
        return _CPUUnpickler(f).load()


# OOD levels per subgroup 
ORDERS = {
    # ISIC
    'isic_age':         ['under_30', '35', '40', '45', '50', '55', '60', '65', '70', '75', '80', '85'],
    'isic_skin_tone':   ['tone_1', 'tone_2', 'tone_3', 'tone_4', 'tone_5'],
    'isic_hair':        ['level_1', 'level_2', 'level_3', 'level_4'],
    'isic_drop':        ['level_1', 'level_2', 'level_3'],
    'isic_ink':         ['level_1', 'level_2', 'level_3', 'level_4'],

    'isic_pc1':         ['bin_1', 'bin_2', 'bin_3', 'bin_4'],
    'isic_resolution':  ['res_224', 'res_112', 'res_56', 'res_28', 'res_14'],

    # MNIST 
    'mnist_blur':       ['plain','low_severity', 'mid_severity', 'high_severity'],
    'mnist_fracture':   ['1', '3', '5', '10'],
    'mnist_thinning':   ['0.1', '0.3', '0.5', '0.7', '0.9'],

    # NIH
    'nih_age':          ['age_0', 'age_10', 'age_20', 'age_30', 'age_40', 'age_50', 'age_60', 'age_70', 'age_80', 'age_90'],
    'nih_disease':      [f'disease_{i}' for i in range(7)],
    'nih_gender':       ['Male', 'Female'],

    # CHEXPERT
    'chexpert_age':     ['age_20', 'age_30', 'age_40', 'age_50', 'age_60', 'age_70', 'age_80', 'age_90'],
    'chexpert_disease': [f'disease_{i}' for i in range(7)],
    'chexpert_gender':  ['Male', 'Female'],
    'chexpert_amb':     ['0', '1'], 


    # VIN
    'vin_disease':      [f'disease_{i}' for i in range(7)],
    'vin_amb':          ['0', '1'], 


}
XLABELS = {
    # ISIC
    'isic_age':       'Age',
    'isic_skin_tone': 'Skin Tone',
    'isic_hair':      'Hair',
    'isic_resolution': 'Effective resolution (px)',
    
    # MNIST
    'mnist_blur':     'Level of blurring',
    'mnist_fracture': 'Number of fractures',

    # NIH 
    'nih_age':         'Age',
    'nih_disease':     'Disease count', 

    # CHEXPERT
    'chexpert_age':     'Age group',
    'chexpert_disease': 'Disease count',
    'chexpert_amb':     'Ambiguity', 


    # VIN
    'vin_disease':       'Disease count',
    'vin_amb':           'Ambiguity',        

}

root = Path(__file__).parent.parent / 'results'

results = {}

legend_map = {
    'mc_dropout':            'MC Dropout',
    'ensemble':              'Deep Ensemble',
    'swag':                  'SWAG',
    'laplace_approximation': 'Laplace Approximation',
    'ddu':                   'DDU',
    'TTA':                   'Test-Time Augmentation',
    'het_xl':                'HET-XL',
    'entropy':               'Entropy',
}
# Every method (used to find result dirs and for prediction-performance plots)
ALL_METHODS = ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'TTA', 'het_xl', 'entropy']
# Methods shown per uncertainty type.
methods = {
    'epistemic_uncertainty': ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu'],
    'aleatoric_uncertainty': ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'TTA', 'het_xl'],
    'total_uncertainty':     ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'TTA', 'entropy'],
}
palette_dict = dict(zip(legend_map.values(), sns.color_palette('tab10', len(legend_map))))
U_COLORS = {
    'total_uncertainty':     'steelblue',
    'aleatoric_uncertainty': 'darkorange',
    'epistemic_uncertainty': 'forestgreen',
}
def load_results(date_overrides=None, experiments=None):
    date_overrides = date_overrides or {}
    results.clear()
    for exp in (experiments if experiments is not None else list(ORDERS)):
        date = date_overrides.get(exp)
        results[exp] = RESULTS_DIR / date / exp

    return results

PLOTS_DIR = Path(__file__).parent.parent / 'plots'
SAVE_SUBDIR = None  # if set, every figure is saved to PLOTS_DIR/SAVE_SUBDIR/<file name>


# Shared helpers 
def _to_np(v):
    arr = np.asarray(v.detach().cpu().numpy() if hasattr(v, 'numpy') else v)
    if arr.ndim >= 2:
        arr = arr.mean(axis=-1)
    return arr.ravel()


def _level_pkl_path(method_path, level):
    """Uncertainty pickle for one level: single-model layout (ood_uncertainty_<level>.pkl)
    """
    p = method_path / f'ood_uncertainty_{level}.pkl'
    if p.exists():
        return p
    p = method_path / level / 'val_uncertainties.pkl'
    return p if p.exists() else None


def _is_per_level_layout(rd):
    """True if results were produced by the per-level-model flow (one model per severity level)."""
    return (rd / 'level_method_comparison_summary.json').exists()


def _numbered_subdirs(d, prefix):
    subs = [p for p in d.glob(f'{prefix}*') if p.is_dir() and p.name.removeprefix(prefix).isdigit()]
    return sorted(subs, key=lambda p: int(p.name.removeprefix(prefix)))


def _run_dirs(mdir):
    """Result dirs of a method, one per trained model: <method>/run_<i>/ when the experiment was run
    with num_runs > 1, otherwise the method dir itself; with cross-validation every one of those is
    split further into its fold_<k>/ dirs. Every plot computes its value per dir and shows the
    mean ± sd over them, so a CV result is the average over folds (and seeds)."""
    runs = _numbered_subdirs(mdir, 'run_') or [mdir]
    return [f for r in runs for f in (_numbered_subdirs(r, 'fold_') or [r])]


def _mean_sd(values, axis=0):
    """Mean and sample sd across runs (sd = 0 where fewer than two finite runs)."""
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(values, axis=axis)
        sd = np.nanstd(values, axis=axis, ddof=1)
    return mean, np.nan_to_num(sd)


def _plot_band(ax, x, mean, sd, color=None, label=None, alpha=0.15, line_alpha=1.0, **kwargs):
    """Line for the mean across runs plus a shaded mean ± sd band (only if there is spread)."""
    line, = ax.plot(x, mean, color=color, label=label, alpha=line_alpha, **kwargs)
    sd = np.nan_to_num(np.asarray(sd, dtype=float))
    if np.any(sd > 0):
        mean = np.asarray(mean, dtype=float)
        ax.fill_between(x, mean - sd, mean + sd, color=line.get_color(), alpha=alpha, linewidth=0)
    return line


def _ood_run_means(rd, method, level, u_type):
    """Per-run mean uncertainty for one method/level (one value per run)."""
    method_path = _method_dir(rd, method)
    if method_path is None:
        return [np.nan]
    means = []
    for run_dir in _run_dirs(method_path):
        p = _level_pkl_path(run_dir, level)
        arr = _extract_uncertainty_array(load_pkl(p), method, u_type) if p is not None else None
        means.append(np.nanmean(arr) if arr is not None and np.isfinite(arr).any() else np.nan)
    return means


def _ood_mean_sd(rd, method, level, u_type):
    """Mean uncertainty for one method/level, averaged over runs, and its sd across runs."""
    return _mean_sd(_ood_run_means(rd, method, level, u_type))


def _ood_samples(rd, method, level, u_type):
    """Per-sample uncertainty for one method/level, pooled (concatenated) over all runs."""
    method_path = _method_dir(rd, method)
    if method_path is None:
        return np.array([])
    chunks = []
    for run_dir in _run_dirs(method_path):
        p = _level_pkl_path(run_dir, level)
        arr = _extract_uncertainty_array(load_pkl(p), method, u_type) if p is not None else None
        if arr is not None:
            chunks.append(arr[np.isfinite(arr)])
    return np.concatenate(chunks) if chunks else np.array([])


def _finite_auroc(labels, scores):
    """AUROC over samples with a finite score (DDU aleatoric is NaN for samples it flags as OOD)."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    mask = np.isfinite(scores)
    labels, scores = labels[mask], scores[mask]
    if len(np.unique(labels)) < 2:
        return np.nan
    return roc_auc_score(labels, scores)


def _save(fig, name):
    if SAVE_SUBDIR is not None:
        out = PLOTS_DIR / SAVE_SUBDIR / Path(name).name
    else:
        out = PLOTS_DIR / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    print(f'Saved → {out}')


def _isic_distribution_counts(experiment, rd=None):
    subgroup = experiment.removeprefix('isic_')
    dataset_cfg = OmegaConf.load(PROJECT_ROOT / 'config' / 'dataset' / 'isic.yaml')
    seed = 11111
    # Rebuild the split the run actually used (seed and CV folds from its saved config; older runs
    # used fold 0 only), with the local data paths
    run_cfg_path = rd / '.hydra' / 'config.yaml' if rd is not None else None
    if run_cfg_path is not None and run_cfg_path.exists():
        run_cfg = OmegaConf.load(run_cfg_path)
        seed = int(run_cfg.get('seed', seed))
        if 'cv' in run_cfg.get('dataset', {}):
            dataset_cfg.cv = run_cfg.dataset.cv
    cfg = OmegaConf.create({
        'seed': seed,
        'data': {'root': str(PROJECT_ROOT / 'data')},
        'dataset': dataset_cfg,
    })
    OmegaConf.resolve(cfg)
    merged = _read_merged_table(cfg)
    # Summed over every split the experiment ran: with CV over all folds, the held-out folds together
    # (the number of images evaluated; each fold's plotted values come from its own share)
    counts = np.zeros(len(ORDERS[experiment]), dtype=int)
    for fold_cfg, train_df, val_df, test_df in iter_isic_splits(cfg, merged):
        if subgroup == 'resolution':
            # Every level is the full test set at a different resolution
            counts += len(test_df)
            continue
        if subgroup == 'pc1':
            # Same split and binning as the experiment: PC1 fitted on train, val images binned along PC1
            frames = build_isic_pc1_frames(fold_cfg, train_df, val_df)
        else:
            # Same as the experiment (isic_adapter.build_isic_loaders): the OOD levels are slices of the validation split
            frames = build_isic_subgroup_slices(val_df, subgroup)
        counts += [len(frames.get(level, [])) for level in ORDERS[experiment]]
    return counts.tolist()


# ── Plot 1: Per-method OOD uncertainty grid (2 × 4) ──────────────────────────
def plot_method_grid(experiment, u_types=None, save=True):
    """2×4 grid of per-method OOD uncertainty line plots. Overlays all u_types on each panel.

    Samples from all runs are pooled per level; the line is the mean and the band is
    seaborn's default 95% bootstrap CI of that mean.
    """
    if u_types is None:
        u_types = ['total_uncertainty','aleatoric_uncertainty', 'epistemic_uncertainty', ]
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd        = results[experiment]
    order     = ORDERS[experiment]
    xlabel    = XLABELS[experiment]
    available = [m for m in ALL_METHODS if (rd / m).is_dir()]

    fig, axes = plt.subplots(2, 4, figsize=(24, 10), sharey=False)
    fig.suptitle(f'{experiment}  —  uncertainty by method', fontsize=14)

    for i, method in enumerate(available[:8]):
        ax = axes[i // 4, i % 4]
        frames = []
        for u_type in u_types:
            if method == 'entropy' and u_type != 'total_uncertainty':
                continue
            if method not in methods.get(u_type, ALL_METHODS):
                continue
            for lv in order:
                scores = _ood_samples(rd, method, lv, u_type)
                frames.append(pd.DataFrame({
                    'level': lv,
                    'uncertainty': u_type.replace('_', ' '),
                    'Uncertainty Score': scores.astype(float),
                }))
        if frames:
            res = pd.concat(frames, ignore_index=True)
            res['level'] = pd.Categorical(res['level'], categories=order, ordered=True)
            palette = {u.replace('_', ' '): U_COLORS.get(u, 'steelblue') for u in u_types}
            sns.lineplot(x='level', y='Uncertainty Score', hue='uncertainty', data=res,
                         palette=palette, linewidth=1.5, ax=ax, legend=(i == 0))
        ax.set_title(legend_map.get(method, method), fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel('Uncertainty Score', fontsize=8)
        ax.tick_params(axis='x', rotation=60, labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    for j in range(len(available), 8):
        axes[j // 4, j % 4].set_visible(False)

    plt.tight_layout()
    if save:
        _save(fig, f'method_grid_{experiment}.pdf')
    plt.show()


# ── Plot 2: Sample distribution per OOD level ────────────────────────────────
def plot_distribution(experiment, save=True):
    """Bar chart of sample counts for each OOD level."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd        = results[experiment]
    order     = ORDERS[experiment]
    xlabel    = XLABELS[experiment]
    available = [m for m in ALL_METHODS if (rd / m).is_dir()]
    ref       = _run_dirs(rd / available[0])[0] if available else None

    if experiment.startswith('isic_'):
        counts = _isic_distribution_counts(experiment, rd)
    else:
        counts = []
        for lv in order:
            p = _level_pkl_path(ref, lv) if ref else None
            if p is not None:
                d = load_pkl(p)
                counts.append(len(_to_np(next(iter(d.values())))))
            else:
                counts.append(0)

    fig, ax = plt.subplots(figsize=(max(6, len(order) * 0.8), 4))
    ax.bar(range(len(order)), counts, color='steelblue')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha='right')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Sample count')
    ax.set_title(f'{experiment}  —  Distributions')
    plt.tight_layout()
    if save:
        _save(fig, f'distribution_{experiment}.pdf')
    plt.show()


# ── Plot 3: OOD-detection AUROC line plot ─────────────────────────────────────
def plot_ood_auroc(experiment, u_type='epistemic_uncertainty', save=True):
    """Per-method OOD-detection AUROC line plot across OOD levels.

    AUROC is computed per OOD level by concatenating ID uncertainty
    (from valid_uncertainties.pkl) and that level's OOD uncertainty.
    With several runs the line is the mean AUROC and the band is ± sd across runs.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd        = results[experiment]
    if _is_per_level_layout(rd):
        print(f'{experiment} was run with one model per level (no shared ID set) — OOD AUROC is not defined.')
        return
    order     = ORDERS[experiment]
    xlabel    = XLABELS[experiment]
    m_list    = methods.get(u_type, ALL_METHODS)
    available = [m for m in m_list if _method_dir(rd, m) is not None]

    fig, ax = plt.subplots(figsize=(max(8, len(order) * 0.7), 5))
    fig.suptitle(f'{experiment}', fontsize=13)

    for method in available:
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue

        run_aurocs = [a for a in (_ood_auroc_per_level(run_dir, method, order, u_type)
                                  for run_dir in _run_dirs(mdir)) if a is not None]
        if not run_aurocs:
            continue
        mean, sd = _mean_sd(run_aurocs)
        label = legend_map.get(method, method)
        _plot_band(ax, order, mean, sd, color=palette_dict.get(label), label=label, linewidth=1.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel('AUROC')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Method', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    plt.tight_layout()
    if save:
        _save(fig, f'ood_auroc_{experiment}_{u_type}.pdf')
    plt.show()


def _ood_auroc_per_level(run_dir, method, order, u_type):
    """OOD-detection AUROC per level for one run (None if the run has no ID uncertainties)."""
    id_path = run_dir / 'valid_uncertainties.pkl'
    if not id_path.exists():
        return None
    id_scores = _extract_uncertainty_array(load_pkl(id_path), method, u_type)
    if id_scores is None or len(id_scores) == 0:
        return None

    aurocs = []
    for lv in order:
        p = run_dir / f'ood_uncertainty_{lv}.pkl'
        if not p.exists():
            aurocs.append(np.nan); continue
        ood_scores = _extract_uncertainty_array(load_pkl(p), method, u_type)
        if ood_scores is None or len(ood_scores) == 0:
            aurocs.append(np.nan); continue

        labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        scores = np.concatenate([id_scores, ood_scores])
        try:
            aurocs.append(_finite_auroc(labels, scores))
        except Exception:
            aurocs.append(np.nan)
    return aurocs


def plot_misclassification_from_id(experiment, u_type='total_uncertainty', save=True):
    """Bar chart of misclassification-detection AUROC per method from ID uncertainties.

    Uses valid_uncertainties.pkl for each method and computes AUROC between:
    - true_labels: predicted_labels != ground_truth
    - scores: selected uncertainty type
    With several runs the bar is the mean AUROC and the error bar is ± sd across runs.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]

    rows = []
    for method in methods.get(u_type, ALL_METHODS):
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue

        for run_dir in _run_dirs(mdir):
            p = run_dir / 'valid_uncertainties.pkl'
            if not p.exists():
                continue

            data = load_pkl(p)
            uncertainty = _extract_uncertainty_array(data, method, u_type)
            gt = data.get('ground_truth')
            pred = data.get('predicted_labels')
            if uncertainty is None or gt is None or pred is None:
                continue

            gt = _to_np(gt).astype(int)
            pred = _to_np(pred).astype(int)
            if len(uncertainty) != len(gt) or len(pred) != len(gt):
                continue

            true_labels = (pred != gt).astype(int)
            if len(np.unique(true_labels)) < 2:
                auroc = np.nan
            else:
                try:
                    auroc = _finite_auroc(true_labels, uncertainty)
                except Exception:
                    auroc = np.nan

            rows.append({'Method': legend_map.get(method, method), 'Run': run_dir.name, 'AUROC': auroc})

    if not rows:
        print(f'No valid ID uncertainty results found for {experiment}'); return

    res = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Method', y='AUROC', hue='Method', data=res, palette=palette_dict, legend=False,
                errorbar='sd', capsize=0.2, ax=ax)
    ax.set_ylabel('AUROC (Misclassification Detection)')
    ax.set_ylim([0.4, 1.0])
    plt.tight_layout()
    if save:
        _save(fig, f'misclassification_{experiment}.pdf')
    plt.show()

# ── Plot 4: Misclassification detection AUROC bar chart ──────────────────────
def _method_dir(rd, m):
    """Resolve a method's result dir case-insensitively (e.g. 'TTA' vs 'tta' on disk)."""
    for cand in (m, m.lower(), m.upper()):
        if (rd / cand).is_dir():
            return rd / cand
    return None


def _amb_task_auroc_barplot(experiment, json_key, title, filename_prefix, save=True, header=None):
    """Shared helper: bar chart of a single AUROC field from amb_task_performance.json per method."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]

    rows = []
    for m in methods.get(json_key.split('auroc_')[-1], ALL_METHODS):
        mdir = _method_dir(rd, m)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            perf_path = run_dir / 'amb_task_performance.json'
            if not perf_path.exists():
                continue
            with open(perf_path) as f:
                perf = json.load(f)
            auroc = perf.get(json_key, float('nan'))
            rows.append({'Method': legend_map.get(m, m), 'Run': run_dir.name, 'AUROC': auroc})

    _auroc_barplot(rows, experiment, title, filename_prefix, save, header=header)


def _auroc_barplot(rows, experiment, title, filename_prefix, save=True, header=None):
    """header: name shown before the title (default: the experiment name)."""
    if not rows:
        print(f'No AUROC results found for {experiment}'); return

    res = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    #ax.set_facecolor('#FBE9EE')  # faded pink background for performance (AUROC) plots
    sns.barplot(x='Method', y='AUROC', hue='Method', data=res, palette=palette_dict, legend=False,
                errorbar='sd', capsize=0.2, ax=ax)
    ymin = min(0.4, max(0.0, res['AUROC'].min() - 0.05))
    ax.set_ylim(ymin, 1.0)
    ax.set_ylabel('AUROC')
    ax.set_title(f'{header} - {title}' if header else f'{experiment}  —  {title}')
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    if save:
        _save(fig, f'{filename_prefix}_{experiment}.pdf')
    plt.show()


def _raw_np(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, 'numpy') else x)


def _miscls_rows_from_id(experiment):
    """Per-run AUROC of total uncertainty for detecting misclassifications, computed from the ID
    (valid) uncertainties; for tasks without amb_task_performance.json."""
    rd = results[experiment]
    rows = []
    for m in methods['total_uncertainty']:
        mdir = _method_dir(rd, m)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            p = run_dir / 'valid_uncertainties.pkl'
            if not p.exists():
                continue
            data = load_pkl(p)
            unc = _extract_uncertainty_array(data, m, 'total_uncertainty')
            gt, pred = data.get('ground_truth'), data.get('predicted_labels')
            if unc is None or gt is None or pred is None:
                continue
            # raw arrays: _to_np would average multilabel (N, C) labels into fractions
            pred, gt = _raw_np(pred), _raw_np(gt)
            probs = data.get('predictions')
            if gt.ndim == 2 and probs is not None and _raw_np(probs).shape == gt.shape:
                # multilabel: threshold the probabilities (TTA stores argmax predicted_labels)
                pred = (_raw_np(probs) > 0.5).astype(int)
            elif pred.ndim == 2 and gt.ndim == 1:    # (N, C) scores, class-index labels
                pred = pred.argmax(axis=-1)
            if pred.shape != gt.shape:
                print(f'  {experiment}/{m}: predicted_labels {pred.shape} vs ground_truth {gt.shape}, skipped')
                continue
            miscls = pred.astype(int) != gt.astype(int)
            if miscls.ndim > 1:                     # multilabel: any wrong label
                miscls = miscls.any(axis=-1)
            if len(unc) != len(miscls) or len(np.unique(miscls)) < 2:
                continue
            rows.append({'Method': legend_map.get(m, m), 'Run': run_dir.name,
                         'AUROC': _finite_auroc(miscls.astype(int), unc)})
    return rows


def plot_misclassification_auroc(experiment, save=True, header=None):
    """Bar chart — AUROC of total predictive uncertainty for detecting misclassifications
    of the underlying model, per method. Works for every task: reads amb_task_performance.json
    when present, otherwise computes the AUROC from the ID uncertainties."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    has_json = any(
        (run_dir / 'amb_task_performance.json').exists()
        for m in methods['total_uncertainty'] if (mdir := _method_dir(rd, m)) is not None
        for run_dir in _run_dirs(mdir)
    )
    title = 'misclassification detection (total uncertainty)' if header else \
        'Misclassification detection (total uncertainty)'
    if has_json:
        _amb_task_auroc_barplot(experiment, 'miscls_auroc_total_uncertainty', title,
                                'misclassification_auroc', save=save, header=header)
    else:
        _auroc_barplot(_miscls_rows_from_id(experiment), experiment, title,
                       'misclassification_auroc', save=save, header=header)


def _miscls_rows(experiment):
    """Per-run misclassification-detection AUROC rows (Method, Run, AUROC) for any experiment."""
    rd = results[experiment]
    rows = []
    for m in methods['total_uncertainty']:
        mdir = _method_dir(rd, m)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            perf_path = run_dir / 'amb_task_performance.json'
            if perf_path.exists():
                with open(perf_path) as f:
                    auroc = json.load(f).get('miscls_auroc_total_uncertainty', float('nan'))
                rows.append({'Method': legend_map.get(m, m), 'Run': run_dir.name, 'AUROC': auroc})
    return rows or _miscls_rows_from_id(experiment)


def miscls_auroc_table(experiments, name, save=True):
    """Table of misclassification-detection AUROC (total uncertainty), mean ± sd over runs.
    Columns = methods, rows = datasets. `experiments` maps row label -> experiment name.
    Saved as <PLOTS_DIR>/<SAVE_SUBDIR>/<name>.csv."""
    cols = [legend_map.get(m, m) for m in methods['total_uncertainty']]
    table = pd.DataFrame(index=list(experiments), columns=cols, dtype=object)
    for label, exp in experiments.items():
        if exp not in results:
            print(f'{exp} not available'); continue
        res = pd.DataFrame(_miscls_rows(exp))
        if res.empty:
            continue
        for method, g in res.groupby('Method'):
            sd = g['AUROC'].std(ddof=1) if len(g) > 1 else 0.0
            table.loc[label, method] = f"{g['AUROC'].mean():.3f}"
    table = table.fillna('–')
    table.index.name = 'Dataset'
    print(f'\n{name}\n{table.to_string()}')
    if save:
        out = PLOTS_DIR / SAVE_SUBDIR if SAVE_SUBDIR is not None else PLOTS_DIR
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / f'{name}.csv')
    return table


def plot_ambiguity_auroc(experiment, save=True):
    """Bar chart — AUROC of aleatoric uncertainty for detecting subjects with uncertain
    labels / multi-rater disagreement, per method."""
    _amb_task_auroc_barplot(
        experiment,
        json_key='amb_auroc_aleatoric_uncertainty',
        title='Ambiguity detection (aleatoric uncertainty)',
        filename_prefix='ambiguity_auroc',
        save=save,
    )


def plot_ambiguity_lines(experiment, save=True):
    """1×3 line plot (epistemic / aleatoric / total): mean uncertainty of the non-ambiguous (0)
    and ambiguous (1) groups, one line per method, read from amb_task_performance.json.
    Band = ± sd across runs (only when num_runs > 1). The legend gives Δ = mean(1) - mean(0)."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    order = ORDERS[experiment]
    u_types = ['epistemic_uncertainty', 'aleatoric_uncertainty', 'total_uncertainty']

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=False)
    fig.suptitle(f'{experiment}  —  mean uncertainty by ambiguity', fontsize=14)
    for ax, u_type in zip(axes, u_types):
        for method in methods.get(u_type, ALL_METHODS):
            mdir = _method_dir(rd, method)
            if mdir is None:
                continue
            runs = []
            for run_dir in _run_dirs(mdir):
                perf_path = run_dir / 'amb_task_performance.json'
                if not perf_path.exists():
                    continue
                with open(perf_path) as f:
                    vals = json.load(f).get(f'amb_dist_{u_type}')
                if vals is not None and len(vals) == len(order):
                    runs.append(vals)
            if not runs:
                continue
            ys, sds = _mean_sd(runs)
            name = legend_map.get(method, method)
            _plot_band(ax, order, ys, sds, color=palette_dict.get(name),
                       label=f'{name} (Δ={ys[-1] - ys[0]:.3g})', linewidth=1.5, marker='o', markersize=4)
        ax.set_title(u_type.replace('_', ' ').title(), fontsize=10)
        ax.set_xlabel(XLABELS[experiment], fontsize=9)
        ax.set_ylabel('Mean uncertainty', fontsize=9)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(['Not ambiguous (0)', 'Ambiguous (1)'] if len(order) == 2 else order, fontsize=8)
        ax.legend(fontsize=7)
    plt.tight_layout()
    if save:
        _save(fig, f'ambiguity_lines_{experiment}.pdf')
    plt.show()


def _amb_majority_labels(run_dir, experiment, gt, rd=None):
    """Majority-vote labels saved by the ambiguity task (amb_majority_labels.npy). Without that
    file only CheXpert can be rebuilt: its uncertain label (-1) -> 0, so majority == (gt == 1).
    VinDr needs the radiologist fractions, which the saved results do not keep, so it borrows the
    file of another method in the same experiment dir (rd) when it fits gt: same shape and equal to
    gt on every non-ambiguous label (the labels depend only on the data split, not the method)."""
    p = run_dir / 'amb_majority_labels.npy'
    if p.exists():
        return np.load(p)
    if experiment.startswith('chexpert'):
        return (gt == 1).astype(np.float32)
    if rd is not None:
        known = gt != -1
        for q in sorted(rd.glob('*/amb_majority_labels.npy')) + sorted(rd.glob('*/run_*/amb_majority_labels.npy')):
            maj = np.load(q)
            if maj.shape == gt.shape and np.array_equal(maj[known], gt[known]):
                return maj
    return None


def plot_ambiguity_prediction_auroc(experiment, average='weighted', header=None, save=True):
    """Prediction AUROC of the not-ambiguous (0) and ambiguous (1) images, one line per method.
    An image is ambiguous when any of its labels is (-1 in amb_task_results.pkl). The "true"
    class is the majority vote (raw >= 0.5; CheXpert's uncertain -> 0). Band = ± sd across runs."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    groups = ['Not ambiguous (0)', 'Ambiguous (1)']
    rows, missing = [], []
    for method in methods['aleatoric_uncertainty']:
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            p = run_dir / 'amb_task_results.pkl'
            if not p.exists():
                continue
            res = load_pkl(p)
            probs = np.concatenate([_raw_np(r['predictions']) for r in res], axis=0)
            gt = np.concatenate([_raw_np(r['ground_truth']) for r in res], axis=0)
            majority = _amb_majority_labels(run_dir, experiment, gt, rd)
            if majority is None or majority.shape != gt.shape:
                missing.append(f'{method}/{run_dir.name}'); continue
            amb = (gt == -1).any(axis=-1)
            for g, mask in zip(groups, (~amb, amb)):
                auroc, _ = _prediction_auroc({'predictions': probs[mask], 'ground_truth': majority[mask]},
                                             average=average)
                rows.append({'Method': legend_map.get(method, method), 'Run': run_dir.name,
                             'Group': g, 'AUROC': auroc, 'N': int(mask.sum())})
    if missing:
        print(f'{experiment}: no amb_majority_labels.npy for {missing}; rerun the ambiguity task to save them')
    if not rows:
        print(f'No ambiguity prediction results for {experiment}'); return

    res = pd.DataFrame(rows)
    n = res.groupby('Group')['N'].first()
    fig, ax = plt.subplots(figsize=(7, 5))
   # ax.set_facecolor('#FBE9EE')  # faded pink background for performance (AUROC) plots
    for label, g in res.groupby('Method', sort=False):
        per_run = g.pivot(index='Run', columns='Group', values='AUROC').reindex(columns=groups)
        mean, sd = _mean_sd(per_run.values)
        _plot_band(ax, groups, mean, sd, color=palette_dict.get(label), label=label, marker='o', ms=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f'{g}\n(n={int(n[g])})' for g in groups])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(f'Prediction AUC')
    ax.set_title(f'{header or experiment} - prediction performance by ambiguity (majority vote)')
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
    plt.tight_layout()
    if save:
        _save(fig, f'ambiguity_prediction_auroc_{average}_{experiment}.pdf')
    plt.show()
    return res


def _amb_task_auroc_compare_barplot(exp1, exp2, col1, col2, json_key, title, filename_prefix, save=True):
    """Shared helper: grouped bar chart comparing an amb_task AUROC field across two experiments."""
    rows = []
    for exp in (exp1, exp2):
        if exp not in results:
            print(f'{exp} not available'); continue
        rd = results[exp]
        for m in methods.get(json_key.split('auroc_')[-1], ALL_METHODS):
            mdir = _method_dir(rd, m)
            if mdir is None:
                continue
            for run_dir in _run_dirs(mdir):
                perf_path = run_dir / 'amb_task_performance.json'
                if not perf_path.exists():
                    continue
                with open(perf_path) as f:
                    perf = json.load(f)
                auroc = perf.get(json_key, float('nan'))
                rows.append({'Method': legend_map.get(m, m), 'Experiment': exp, 'Run': run_dir.name, 'AUROC': auroc})

    if not rows:
        print(f'No amb_task_performance.json results found for {exp1} / {exp2}'); return

    res = pd.DataFrame(rows)
    hue_palette = {
        exp1: col1,
        exp2: col2,
    }
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x='Method', y='AUROC', hue='Experiment', data=res, palette=hue_palette,
                errorbar='sd', capsize=0.1, ax=ax)
    ymin = min(0.4, max(0.0, res['AUROC'].min() - 0.05))
    ax.set_ylim(ymin, 1.0)
    ax.set_ylabel('AUROC')
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=15)
    ax.legend(title='Dataset')
    plt.tight_layout()
    if save:
        _save(fig, f'{filename_prefix}_{exp1}_vs_{exp2}.pdf')
    plt.show()


def plot_misclassification_auroc_compare(exp1, exp2, save=True):
    """Grouped bar chart — misclassification-detection AUROC (total predictive uncertainty),
    per method, comparing two experiments side by side ('vin_amb' vs 'chexpert_amb')."""
    _amb_task_auroc_compare_barplot(
        exp1, exp2,
        '#3B75AF', '#BCBD45',
        json_key='miscls_auroc_total_uncertainty',
        title=f'{exp1} vs {exp2}  —  Misclassification detection (total uncertainty)',
        filename_prefix='misclassification_auroc_compare',
        save=save,
    )


def plot_ambiguity_auroc_compare(exp1, exp2, save=True):
    """Grouped bar chart — ambiguity-detection AUROC (aleatoric uncertainty), per method,
    comparing two experiments side by side ('vin_amb' vs 'chexpert_amb')."""
    _amb_task_auroc_compare_barplot(
        exp1, exp2, '#3B75AF', '#C53A32',
        json_key='amb_auroc_aleatoric_uncertainty',
        title=f'{exp1} vs {exp2}  —  Ambiguity detection (aleatoric uncertainty)',
        filename_prefix='ambiguity_auroc_compare',
        save=save,
    )


def _extract_uncertainty_array(d, method, u_type):
    """Return flattened uncertainty array for a given method/type with DDU fallback."""
    if method == 'ddu' and u_type == 'epistemic_uncertainty':
        if 'epistemic_uncertainty' in d:
            return _to_np(d['epistemic_uncertainty'])
        if 'total_uncertainty' in d and 'aleatoric_uncertainty' in d:
            return _to_np(d['total_uncertainty']) - _to_np(d['aleatoric_uncertainty'])
        return None
    if u_type not in d:
        return None
    return _to_np(d[u_type])


def _bin_value(level_name):
    """Numeric attribute value of a chest subgroup bin: 'age_40' -> 45 (decade centre),
    'disease_3' -> 3. Returns None for names that can't be parsed (e.g. 'age_group_1')."""
    prefix, _, tail = level_name.rpartition('_')
    if not tail.isdigit() or prefix not in ('age', 'disease'):
        return None
    v = int(tail)
    return v + 5 if prefix == 'age' else v


def _extreme_auroc_from_pickles(mdir, method, kind, target_frac=0.25,
                                u_type='epistemic_uncertainty'):
    """AUROC of an uncertainty score for detecting the ~target_frac most extreme test samples.

    The test set is the union of the per-bin `ood_uncertainty_<bin>.pkl` files (the model was
    trained on all subgroups, so the validation set is *not* used as an "in-distribution" set).
    Samples are ranked by extremeness:
      - kind='age':     distance of the age-bin centre from the test-set median age (both tails)
      - kind='disease': disease count (upper tail; 0 findings is the common case)
    Bins are atomic (all samples in a bin share the same attribute value), so the positive set is
    the set of most-extreme whole bins whose share of the test set is closest to target_frac.

    Returns (auroc, actual_positive_fraction, positive_bin_names).
    """
    files = {}
    for p in mdir.glob('ood_uncertainty_*.pkl'):
        name = p.stem.removeprefix('ood_uncertainty_')
        v = _bin_value(name)
        if v is not None:
            files[name] = (v, p)
    if not files:
        return np.nan, np.nan, []

    scores, values = [], []
    for name, (v, p) in files.items():
        s = _extract_uncertainty_array(load_pkl(p), method, u_type)
        if s is None or len(s) == 0:
            continue
        scores.append(np.asarray(s, dtype=float).ravel())
        values.append(np.full(len(scores[-1]), v, dtype=float))
    if not scores:
        return np.nan, np.nan, []
    scores, values = np.concatenate(scores), np.concatenate(values)

    if kind == 'age':
        extremeness = np.abs(values - np.median(values))
    elif kind == 'disease':
        extremeness = values
    else:
        raise ValueError(f"kind must be 'age' or 'disease', got {kind!r}")

    # Candidate cut-offs at whole-bin boundaries; pick the one closest to target_frac.
    n = len(extremeness)
    cutoffs = np.unique(extremeness)
    fracs = np.array([(extremeness >= c).mean() for c in cutoffs])
    valid = fracs < 1.0  # need at least one negative
    if not valid.any():
        return np.nan, np.nan, []
    best = cutoffs[valid][np.argmin(np.abs(fracs[valid] - target_frac))]
    labels = (extremeness >= best).astype(int)

    pos_bins = sorted(
        (name for name, (v, _) in files.items()
         if (abs(v - np.median(values)) if kind == 'age' else v) >= best),
        key=lambda nm: files[nm][0],
    )
    try:
        auroc = float(_finite_auroc(labels, scores))
    except Exception:
        auroc = np.nan
    return auroc, labels.sum() / n, pos_bins


def plot_chest_epistemic_auroc_compare(date_overrides=None, target_frac=0.25, save=True):
    """Grouped bar chart: AUROC of the epistemic uncertainty score as a detector of the
    ~25 % most extreme ages / disease counts in the chest X-ray test sets.

    Positives = most extreme ~target_frac of the test set (both age tails; highest disease
    counts), negatives = the rest of the test set. See `_extreme_auroc_from_pickles`.

    Expects date_overrides with keys:
    - chexpert_age
    - chexpert_disease
    - nih_age
    - nih_disease
    """
    expected = ['chexpert_age', 'chexpert_disease', 'nih_age', 'nih_disease']

    missing = [k for k in expected if k not in date_overrides]
    if missing:
        print(f'Missing dates for: {missing}'); return

    exp_specs = [
        ('chexpert_age', 'CheXpert - Age Shift', '#E07A1F'),
        ('chexpert_disease', 'CheXpert - Disease Shift', '#4DAA57'),
        ('nih_age', 'NIH - Age Shift', '#C56A1A'),
        ('nih_disease', 'NIH - Disease Shift', '#2F8F3B'),
    ]

    method_order = methods['epistemic_uncertainty']
    rows = []

    for exp, label, _ in exp_specs:
        kind = 'age' if exp.endswith('_age') else 'disease'
        rd = RESULTS_DIR / date_overrides[exp] / exp
        for method in method_order:
            mdir = _method_dir(rd, method)
            if mdir is None:
                continue
            for run_dir in _run_dirs(mdir):
                auroc, frac, pos_bins = _extreme_auroc_from_pickles(
                    run_dir, method, kind, target_frac=target_frac,
                    u_type='epistemic_uncertainty')
                rows.append({
                    'MethodKey': method,
                    'Method': legend_map.get(method, method),
                    'Shift': label,
                    'Run': run_dir.name,
                    'AUROC_pct': np.nan if np.isnan(auroc) else auroc * 100.0,
                    'PosFrac': frac,
                    'PosBins': ', '.join(pos_bins),
                })

    res = pd.DataFrame(rows)
    res = res.dropna(subset=['AUROC_pct'])
    if res.empty:
        print('No chest epistemic AUROC values could be computed.'); return

    # Report which bins were labelled "extreme" and what share of the test set they make up.
    split_info = res.groupby('Shift')[['PosFrac', 'PosBins']].first()
    for shift, r in split_info.iterrows():
        print(f'{shift:26s} positives = {r.PosFrac:6.1%} of test set  [{r.PosBins}]')

    fig, ax = plt.subplots(figsize=(14, 3))
    hue_palette = {label: color for _, label, color in exp_specs}
    sns.barplot(
        x='Method',
        y='AUROC_pct',
        hue='Shift',
        data=res,
        order=[legend_map.get(m, m) for m in method_order],
        hue_order=[label for _, label, _ in exp_specs],
        palette=hue_palette,
        errorbar='sd',
        capsize=0.1,
        ax=ax,
    )

    ax.set_ylabel('AUROC (%)')
    ax.set_xlabel('Method')
    lower = max(0.0, np.floor((res['AUROC_pct'].min() - 5.0) / 5.0) * 5.0)
    ax.set_ylim(lower, 100.0)
    ax.tick_params(axis='x', rotation=14)
    ax.legend(title='', loc='upper left', bbox_to_anchor=(1.01, 0.98))

    plt.tight_layout()
    if save:
        _save(fig, 'chest_epistemic_ood_auroc_compare.pdf')
    plt.show()


def _draw_uncertainty_lines(ax, experiment, u_type, normalize=True):
    """Draw one line per method for *u_type* on *ax* (mean ± sd over runs). With normalize,
    each method is divided by the max of its mean curve, shown in the legend label."""
    rd, order = results[experiment], ORDERS[experiment]
    allowed_u_types = {'entropy': {'total_uncertainty'},
                       'TTA': {'aleatoric_uncertainty', 'total_uncertainty'}}
    for method in methods.get(u_type, ALL_METHODS):
        if u_type not in allowed_u_types.get(method, {u_type}) or _method_dir(rd, method) is None:
            continue
        ys, sds = zip(*(_ood_mean_sd(rd, method, lv, u_type) for lv in order))
        ys, sds = np.asarray(ys, dtype=float), np.asarray(sds, dtype=float)
        name = label = legend_map.get(method, method)
        if normalize:
            factor = np.nanmax(ys) if np.any(np.isfinite(ys)) else np.nan
            if np.isfinite(factor) and factor != 0:
                ys, sds = ys / factor, sds / factor
                label = f'{name} (max={factor:.3g})'
        _plot_band(ax, order, ys, sds, color=palette_dict.get(name), linestyle='-', linewidth=1.6, label=label)
    ax.set_xlabel(XLABELS[experiment])
    ax.set_ylabel('Normalized Uncertainty Score' if normalize else 'Uncertainty Score')
    ax.tick_params(axis='x', rotation=45, labelsize=8)


# Experiment pairs drawn side by side by plot_uncertainty_pair: dataset -> (experiments, title)
PAIRS = {
    'isic':     (('isic_age', 'isic_skin_tone'), 'MILK'),
    'chexpert': (('chexpert_age', 'chexpert_disease'), 'CheXpert'),
    'nih':      (('nih_age', 'nih_disease'), 'NIH'),
}


def plot_uncertainty_pair(dataset, u_type='epistemic_uncertainty', normalize=True, sharey=True, save=True):
    """Plot one uncertainty type (*u_type*) for the two experiments of *dataset* (a key of PAIRS)
    side by side, one line per method. Each legend lists the method's normalisation factor
    (max of its mean curve), which differs per experiment. Saved as e.g.
    normalized_plots/nih_aleatoric_nih_age_nih_disease_normalized.pdf."""
    experiments, title = PAIRS[dataset]
    missing = [e for e in experiments if e not in results]
    if missing:
        print(f'{missing} not available'); return
    fig, axes = plt.subplots(1, len(experiments), figsize=(7.5 * len(experiments), 5.5), sharey=sharey)
    for ax, exp in zip(np.atleast_1d(axes), experiments):
        _draw_uncertainty_lines(ax, exp, u_type, normalize)
        ax.legend(fontsize=5, loc='upper right')
    for ax in np.atleast_1d(axes)[1:]:
        ax.set_ylabel('')
    np.atleast_1d(axes)[0].set_ylabel('Normalized Uncertainty Score')
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    ax.set_ylim(0, 1)
    if save:
        suffix = '_normalized' if normalize else ''
        subfolder = 'normalized_plots' if normalize else 'not_normalized_plots'
        _save(fig, f'{subfolder}/{dataset}_{u_type.split("_")[0]}_{"_".join(experiments)}{suffix}.pdf')
    plt.show()


def plot_uncertainty_single(experiment, u_type='aleatoric_uncertainty', normalize=True, save=True, title=None):
    """Single-window plot of one uncertainty type, one line per method, normalisation factor in
    the legend. Works for level experiments (e.g. isic_resolution) and for ambiguity experiments
    (x = ambiguity 0/1, read from amb_task_performance.json)."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    order = ORDERS[experiment]
    fig, ax = plt.subplots(figsize=(max(7, len(order) * 0.9), 5.5))
    if experiment.endswith('_amb'):
        rd = results[experiment]
        for method in methods.get(u_type, ALL_METHODS):
            mdir = _method_dir(rd, method)
            if mdir is None:
                continue
            runs = []
            for run_dir in _run_dirs(mdir):
                perf_path = run_dir / 'amb_task_performance.json'
                if perf_path.exists():
                    with open(perf_path) as f:
                        vals = json.load(f).get(f'amb_dist_{u_type}')
                    if vals is not None and len(vals) == len(order):
                        runs.append(vals)
            if not runs:
                continue
            ys, sds = _mean_sd(runs)
            name, label = legend_map.get(method, method), legend_map.get(method, method)
            if normalize:
                factor = np.nanmax(ys)
                if np.isfinite(factor) and factor != 0:
                    ys, sds = ys / factor, sds / factor
                    label = f'{name} (max={factor:.3g})'
            _plot_band(ax, order, ys, sds, color=palette_dict.get(name), label=label, linewidth=1.6,
                       marker='o', markersize=4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(['Not ambiguous (0)', 'Ambiguous (1)'] if len(order) == 2 else order)
        ax.set_xlabel(XLABELS[experiment])
        ax.set_ylabel('Normalized Uncertainty Score' if normalize else 'Uncertainty Score')
        ax.set_ylim(0,1)
    else:
        _draw_uncertainty_lines(ax, experiment, u_type, normalize)
    ax.set_ylabel('Normalized Uncertainty Score')
    ax.legend(fontsize=7, loc='upper left')
    ax.set_title(experiment if title is None else title)
    ax.set_ylim(0,1)
    plt.tight_layout()
    if save:
        suffix = '_normalized' if normalize else ''
        _save(fig, f'single_{u_type.split("_")[0]}_{experiment}{suffix}.pdf')
    plt.show()


def plot_dominant_rank_per_level(experiment, exclude=(), save=True):
    """Share of OOD samples per level where the aleatoric (A) or epistemic (E) uncertainty has
    the lower rank (ties = T), one panel per method. For each method AU and EU are ranked over
    all OOD samples of all levels and runs together (rank 1 = most uncertain), which removes the
    scale difference between AU and EU. Samples with a non-finite AU or EU are dropped; methods
    without a separate AU / EU (entropy, TTA) are skipped. Returns the counts table."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    levels = ORDERS[experiment]
    ood_methods = [m for m in methods['epistemic_uncertainty']
                   if m not in exclude and _method_dir(rd, m) is not None]
    rows = []
    for m in ood_methods:
        for run_dir in _run_dirs(_method_dir(rd, m)):
            for lv in levels:
                pth = _level_pkl_path(run_dir, lv)
                if pth is None:
                    continue
                u = load_pkl(pth)
                rows.append(pd.DataFrame({
                    'method': m, 'level': lv, 'run': run_dir.name,
                    'au': _extract_uncertainty_array(u, m, 'aleatoric_uncertainty'),
                    'eu': _extract_uncertainty_array(u, m, 'epistemic_uncertainty'),
                }))
    if not rows:
        print(f'No OOD results found for {experiment}'); return
    ood = pd.concat(rows, ignore_index=True)
    ood = ood[np.isfinite(ood['au']) & np.isfinite(ood['eu'])].reset_index(drop=True)
    level_order = [lv for lv in levels if lv in set(ood['level'])]
    ood['level'] = pd.Categorical(ood['level'], categories=level_order, ordered=True)
    r_a = ood.groupby('method')['au'].rank(method='average', ascending=False)
    r_e = ood.groupby('method')['eu'].rank(method='average', ascending=False)
    ood['dominant_rank'] = np.select([r_a < r_e, r_e < r_a], ['A', 'E'], 'T')

    keys = ['A', 'E', 'T']
    colors = {'A': '#DD8452', 'E': '#55A868', 'T': '#9E9E9E'}
    counts = pd.crosstab([ood['method'], ood['level']], ood['dominant_rank']).reindex(columns=keys, fill_value=0)
    counts['n'] = counts.sum(axis=1)
    counts = counts.reset_index()

    plotted = [m for m in ood_methods if m in set(ood['method'])]
    ncols = min(3, len(plotted))
    nrows = int(np.ceil(len(plotted) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(4.5, 0.55 * len(level_order)) * ncols, 3.6 * nrows),
                             sharey=True, squeeze=False)
    for ax, m in zip(axes.flat, plotted):
        c = counts[counts['method'] == m].set_index('level').reindex(level_order)[keys + ['n']].fillna(0)
        frac = c[keys].div(c['n'].replace(0, np.nan), axis=0)
        frac = frac.loc[:, (frac > 0).any()]
        frac.plot.bar(ax=ax, stacked=True, color=[colors[k] for k in frac.columns], width=0.85,
                      edgecolor='white', linewidth=0.3, legend=False)
        for container in ax.containers:
            ax.bar_label(container, labels=[f'{w:.0%}' if w >= 0.08 else '' for w in container.datavalues],
                         label_type='center', fontsize=6, color='white')
        ax.set_xticklabels([f'{lv}\n(n={int(n)})' for lv, n in zip(c.index, c['n'])], rotation=45, ha='right', fontsize=7)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(legend_map.get(m, m), fontsize=9)
        ax.set_xlabel(XLABELS.get(experiment, 'OOD level'), fontsize=8)
        ax.set_ylabel('Share of samples')
    for ax in list(axes.flat)[len(plotted):]:
        ax.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in keys]
    fig.legend(handles, ['Aleatoric', 'Epistemic', 'T (tie)'], title='Dominant rank',
               loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.suptitle(f'Dominant uncertainty rank per sample and OOD level ({experiment})')
    sns.despine(fig=fig)
    fig.tight_layout()
    if save:
        _save(fig, f'disentanglement_dominant_rank_per_level_{experiment}.pdf')
    plt.show()
    return counts


def plot_auroc_line(experiment, u_type='epistemic_uncertainty', save=True):
    """OOD-detection AUROC vs. distortion level for one experiment, one line per method."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    if _is_per_level_layout(rd):
        print(f'{experiment} was run with one model per level (no shared ID set) — OOD AUROC is not defined.')
        return
    order = ORDERS[experiment]

    fig, ax = plt.subplots(figsize=(max(8, len(order) * 0.7), 6))
    for method in methods.get(u_type, ALL_METHODS):
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue
        run_aurocs = []
        for run_dir in _run_dirs(mdir):
            id_uncertainty = _to_np(load_pkl(run_dir / 'valid_uncertainties.pkl')[u_type])
            aurocs = []
            for level in order:
                uncertainty = _to_np(load_pkl(run_dir / f'ood_uncertainty_{level}.pkl')[u_type])
                true_labels = np.concatenate([np.zeros_like(id_uncertainty), np.ones_like(uncertainty)])
                uncertainty_scores = np.concatenate([id_uncertainty, uncertainty])  # higher = more OOD-like
                aurocs.append(roc_auc_score(true_labels, uncertainty_scores))
            run_aurocs.append(aurocs)
        mean, sd = _mean_sd(run_aurocs)
        label = legend_map.get(method, method)
        _plot_band(ax, order, mean, sd, color=palette_dict.get(label), label=label)
    ax.set_title(experiment)
    ax.set_xlabel(XLABELS[experiment])
    ax.set_ylabel('AUROC')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(loc='upper left', fontsize=6)
    plt.tight_layout()
    if save:
        _save(fig, f'auroc_line_{experiment}_{u_type}.pdf')
    plt.show()


# ── Classification performance ─────────────────────────────────
def _split_pkl_path(run_dir, split):
    """Pickle for the ID validation set ('ID') or one OOD level."""
    if split == 'ID':
        p = run_dir / 'valid_uncertainties.pkl'
        return p if p.exists() else None
    return _level_pkl_path(run_dir, split)


PRED_AUROC_LABELS = {
    'micro':    'AUC (micro-avg., OvR)',
    'weighted': 'AUC (prevalence-weighted OvR)',
    'macro':    'AUC (macro-avg., OvR)',
}

def _prediction_auroc(d, average='micro', min_pos=1):
    """One-vs-rest AUROC of the predicted class probabilities in one pickle.

    Single-label (ground truth = class ids): class c vs. the rest, scored by P(c).
    Multi-label (ground truth = (N, C) multi-hot): every label scored by its own probability.

    average:
      'micro'    - all (sample, class) pairs pooled into one ROC curve. Needs no per-class AUROC, so
                   classes missing from a small level are no problem.
      'weighted' - per-class AUROC weighted by the number of positives of that class in the split.
      'macro'    - unweighted mean of the per-class AUROCs.
    For 'weighted' / 'macro' only classes with at least *min_pos* positives and one negative in this
    split are used (small OOD levels often miss some classes).
    Returns (auroc, number of classes with at least one positive)."""
    def raw(v):
        return np.asarray(v.detach().cpu().numpy() if hasattr(v, 'numpy') else v)

    probs = raw(d['predictions']).astype(float)
    gt = raw(d['ground_truth'])
    if probs.ndim != 2:
        return np.nan, 0
    if gt.ndim == 2 and gt.shape[1] > 1:
        onehot = (gt > 0).astype(int)
    else:
        gt = gt.ravel().astype(int)
        onehot = np.zeros_like(probs, dtype=int)
        onehot[np.arange(len(gt)), gt] = 1
    n_present = int((onehot.sum(axis=0) > 0).sum())

    if average == 'micro':
        y, s = onehot.ravel(), probs.ravel()
        mask = np.isfinite(s)
        y, s = y[mask], s[mask]
        return (roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan), n_present
    if average not in ('weighted', 'macro'):
        raise ValueError(f"average must be 'micro', 'weighted' or 'macro', got {average!r}")

    aucs, weights = [], []
    for c in range(probs.shape[1]):
        y, s = onehot[:, c], probs[:, c]
        mask = np.isfinite(s)
        y, s = y[mask], s[mask]
        if y.sum() >= min_pos and (y == 0).any():
            aucs.append(roc_auc_score(y, s))
            weights.append(y.sum())
    if not aucs:
        return np.nan, n_present
    w = np.asarray(weights, float) if average == 'weighted' else None
    return float(np.average(aucs, weights=w)), n_present


def plot_prediction_auroc(experiment, average='micro', min_pos=1, show_id=True, save=True, ax=None,
                          exclude=()):
    """Prediction-task AUROC per OOD level, one line per method. *average*: 'micro' (default),
    'weighted' or 'macro'; see _prediction_auroc.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    order = ORDERS[experiment]
    splits = (['ID'] if show_id else []) + order

    rows = []
    for method in [m for m in ALL_METHODS if m not in exclude]:
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            for split in splits:
                p = _split_pkl_path(run_dir, split)
                if p is None:
                    continue
                d = load_pkl(p)
                auroc, n_cls = _prediction_auroc(d, average=average, min_pos=min_pos)
                rows.append({'Method': legend_map.get(method, method), 'Run': run_dir.name, 'Split': split,
                             'AUROC': auroc, 'N': len(d['ground_truth']), 'Classes present': n_cls})
    if not rows:
        print(f'No prediction results found for {experiment}'); return
    res = pd.DataFrame(rows)
    levels = [lv for lv in order if lv in set(res['Split'])]
    n_per_level = res.groupby('Split')['N'].first()

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, len(levels) * 0.7), 5.5))
    for label, g in res[res['Split'] != 'ID'].groupby('Method', sort=False):
        per_run = g.pivot(index='Run', columns='Split', values='AUROC').reindex(columns=levels)
        mean, sd = _mean_sd(per_run.values)
        _plot_band(ax, levels, mean, sd, color=palette_dict.get(label), label=label, marker='o', ms=3)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f'{lv}\n(n={int(n_per_level[lv])})' for lv in levels], rotation=90, ha='right', fontsize=10)
    ax.set_xlabel(XLABELS.get(experiment, 'OOD level'))
    ax.set_ylabel(f'Prediction AUC')
    if not standalone:
        return res
    ax.set_title(f'{experiment}')
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
    plt.tight_layout()
    if save:
        _save(fig, f'prediction_auroc_{average}_{experiment}.pdf')
    plt.show()

    table = res.groupby(['Method', 'Split'], sort=False)['AUROC'].mean().unstack('Split')
    table = table.reindex(columns=[s for s in splits if s in table.columns])
    try:
        from IPython.display import display
        display(table)
    except ImportError:
        print(table)
    return res


