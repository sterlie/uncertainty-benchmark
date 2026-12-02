import io, json, os, pickle, warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score

from src.datasets.isic import build_isic_subgroup_slices
from src.experiments.datasets.isic_adapter import (
    _read_merged_table,
    _split_kfold,
    _split_single,
    build_isic_pc1_frames,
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


# ── OOD levels per subgroup ───────────────────────────────────────────────────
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
    #'mnist_fracture':   ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'],
    'mnist_fracture':   ['1', '3', '5', '10'],
    'mnist_thinning':   ['0.1', '0.3', '0.5', '0.7', '0.9'],

    # NIH
    'nih_age':          ['age_0', 'age_10', 'age_20', 'age_30', 'age_40', 'age_50', 'age_60', 'age_70', 'age_80', 'age_90'],
    'nih_disease':      [f'disease_{i}' for i in range(7)],
    'nih_gender':       ['Male', 'Female'],

    # CHEXPERT
    'chexpert_age':     ['age_20', 'age_30', 'age_40', 'age_50', 'age_60', 'age_70', 'age_80', 'age_90'],
    #'chexpert_age':     ['age_group_0', 'age_group_1', 'age_group_2'] ,
    'chexpert_disease': [f'disease_{i}' for i in range(7)],
    'chexpert_gender':  ['Male', 'Female'],


    # VIN
    'vin_disease':      [f'disease_{i}' for i in range(7)],



}
NO_FINDINGS = {
    'isic' : 'isic_bin_plot(EXPERIMENT)',


}
XLABELS = {
    # ISIC
    'isic_age':       'Age',
    'isic_skin_tone': 'Skin Tone',
    'isic_hair':      'Hair',
    'isic_drop':      'Level of dermoscopy liquid',
    'isic_ink':       'Ink level',

    'isic_pc1':        'Bin number',
    'isic_resolution': 'Effective resolution (px)',
    
    # MNIST
    'mnist_blur':     'Level of blurring',
    'mnist_fracture': 'Number of fractures',
    'mnist_thinning': 'Thinning strength',

    # NIH 
    'nih_age':         'Age',
    'nih_disease':     'Disease count', 
    'nih_gender':      'Gender',

    # CHEXPERT
    'chexpert_age':     'Age group',
    'chexpert_disease': 'Disease count',
    'chexpert_gender':  'Gender',

    # VIN
    'vin_disease':       'Disease count'       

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
methods = {
    'epistemic_uncertainty': ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'het_xl'],
    'aleatoric_uncertainty': ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'TTA', 'het_xl', 'entropy'],
    'total_uncertainty':     ['mc_dropout', 'ensemble', 'swag', 'laplace_approximation', 'ddu', 'TTA', 'het_xl', 'entropy'],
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



# ── Shared helpers ────────────────────────────────────────────────────────────
def _to_np(v):
    arr = np.asarray(v.detach().cpu().numpy() if hasattr(v, 'numpy') else v)
    if arr.ndim >= 2:
        arr = arr.mean(axis=-1)
    return arr.ravel()


def _level_pkl_path(method_path, level):
    """Uncertainty pickle for one level: single-model layout (ood_uncertainty_<level>.pkl),
    falling back to the per-level-model layout (<level>/val_uncertainties.pkl)."""
    p = method_path / f'ood_uncertainty_{level}.pkl'
    if p.exists():
        return p
    p = method_path / level / 'val_uncertainties.pkl'
    return p if p.exists() else None


def _is_per_level_layout(rd):
    """True if results were produced by the per-level-model flow (one model per severity level)."""
    return (rd / 'level_method_comparison_summary.json').exists()


def _run_dirs(mdir):
    """Per-seed result dirs of a method: <method>/run_<i>/ when the experiment was run with
    num_runs > 1, otherwise just the method dir itself."""
    runs = [p for p in mdir.glob('run_*') if p.is_dir() and p.name.removeprefix('run_').isdigit()]
    return sorted(runs, key=lambda p: int(p.name.removeprefix('run_'))) or [mdir]


def _mean_sd(values, axis=0):
    """Mean and sample sd across runs (sd = 0 where fewer than two finite runs)."""
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(values, axis=axis)
        sd = np.nanstd(values, axis=axis, ddof=1)
    return mean, np.nan_to_num(sd)


def _plot_band(ax, x, mean, sd, color=None, label=None, alpha=0.15, **kwargs):
    """Line for the mean across runs plus a shaded mean ± sd band (only if there is spread)."""
    line, = ax.plot(x, mean, color=color, label=label, **kwargs)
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
    out = Path(__file__).parent.parent / 'plots' / name
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    print(f'Saved → {out}')


def _isic_distribution_counts(experiment):
    subgroup = experiment.removeprefix('isic_')
    dataset_cfg = OmegaConf.load(PROJECT_ROOT / 'config' / 'dataset' / 'isic.yaml')
    cfg = OmegaConf.create({
        'seed': 11111,
        'data': {'root': str(PROJECT_ROOT / 'data')},
        'dataset': dataset_cfg,
    })
    OmegaConf.resolve(cfg)
    merged = _read_merged_table(cfg)
    split = _split_kfold if cfg.dataset.get('cv', {}).get('enabled', False) else _split_single
    if subgroup == 'resolution':
        # Every level is the full test set at a different resolution
        _, _, test_df = split(cfg, merged)
        return [len(test_df)] * len(ORDERS[experiment])
    if subgroup == 'pc1':
        # Same split and binning as the experiment: PC1 fitted on train, val images binned along PC1
        train_df, val_df, _ = split(cfg, merged)
        test_frames = build_isic_pc1_frames(cfg, train_df, val_df)
        return [len(test_frames.get(level, [])) for level in ORDERS[experiment]]

    # Same as the experiment (isic_adapter.build_isic_loaders): the OOD levels are slices of the validation split
    _, val_df, _ = split(cfg, merged)
    subgroup_frames = build_isic_subgroup_slices(val_df, subgroup)
    return [len(subgroup_frames.get(level, [])) for level in ORDERS[experiment]]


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
    available = [m for m in methods['total_uncertainty'] if (rd / m).is_dir()]

    fig, axes = plt.subplots(2, 4, figsize=(24, 10), sharey=False)
    fig.suptitle(f'{experiment}  —  uncertainty by method', fontsize=14)

    for i, method in enumerate(available[:8]):
        ax = axes[i // 4, i % 4]
        frames = []
        for u_type in u_types:
            if method == 'entropy' and u_type != 'total_uncertainty':
                continue
            if method not in methods.get(u_type, methods['total_uncertainty']):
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
    available = [m for m in methods['total_uncertainty'] if (rd / m).is_dir()]
    ref       = _run_dirs(rd / available[0])[0] if available else None

    if experiment.startswith('isic_'):
        counts = _isic_distribution_counts(experiment)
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
    m_list    = methods.get(u_type, methods['total_uncertainty'])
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
    for method in methods.get(u_type, methods['total_uncertainty']):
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


def _amb_task_auroc_barplot(experiment, json_key, title, filename_prefix, save=True):
    """Shared helper: bar chart of a single AUROC field from amb_task_performance.json per method."""
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]

    rows = []
    for m in methods['total_uncertainty']:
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

    if not rows:
        print(f'No amb_task_performance.json results found for {experiment}'); return

    res = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x='Method', y='AUROC', hue='Method', data=res, palette=palette_dict, legend=False,
                errorbar='sd', capsize=0.2, ax=ax)
    ymin = min(0.4, max(0.0, res['AUROC'].min() - 0.05))
    ax.set_ylim(ymin, 1.0)
    ax.set_ylabel('AUROC')
    ax.set_title(f'{experiment}  —  {title}')
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    if save:
        _save(fig, f'{filename_prefix}_{experiment}.pdf')
    plt.show()


def plot_misclassification_auroc(experiment, save=True):
    """Bar chart — AUROC of total predictive uncertainty for detecting misclassifications
    of the underlying model, per method."""
    _amb_task_auroc_barplot(
        experiment,
        json_key='miscls_auroc_total_uncertainty',
        title='Misclassification detection (total uncertainty)',
        filename_prefix='misclassification_auroc',
        save=save,
    )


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


def _amb_task_auroc_compare_barplot(exp1, exp2, col1, col2, json_key, title, filename_prefix, save=True):
    """Shared helper: grouped bar chart comparing an amb_task AUROC field across two experiments."""
    rows = []
    for exp in (exp1, exp2):
        if exp not in results:
            print(f'{exp} not available'); continue
        rd = results[exp]
        for m in methods['total_uncertainty']:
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


def _ood_auroc_from_pickles(mdir, method, experiment, u_type='epistemic_uncertainty'):
    """Compute OOD AUROC from saved ID/OOD uncertainty pickles in one (run) result dir."""
    id_path = mdir / 'valid_uncertainties.pkl'
    if not id_path.exists():
        return np.nan
    id_data = load_pkl(id_path)
    id_scores = _extract_uncertainty_array(id_data, method, u_type)
    if id_scores is None or len(id_scores) == 0:
        return np.nan

    configured_levels = ORDERS.get(experiment, [])
    levels = []
    for lv in configured_levels:
        if (mdir / f'ood_uncertainty_{lv}.pkl').exists():
            levels.append(lv)

    # Fallback for legacy naming (e.g. chexpert age_group_* runs).
    if not levels:
        detected = []
        for p in mdir.glob('ood_uncertainty_*.pkl'):
            suffix = p.stem.removeprefix('ood_uncertainty_')
            if suffix:
                detected.append(suffix)

        def _level_sort_key(name):
            parts = name.split('_')
            tail = parts[-1] if parts else name
            return (name.rstrip('0123456789'), int(tail) if tail.isdigit() else tail)

        levels = sorted(set(detected), key=_level_sort_key)

    ood_chunks = []
    for lv in levels:
        p = mdir / f'ood_uncertainty_{lv}.pkl'
        if not p.exists():
            continue
        ood_data = load_pkl(p)
        ood_scores = _extract_uncertainty_array(ood_data, method, u_type)
        if ood_scores is None or len(ood_scores) == 0:
            continue
        ood_chunks.append(ood_scores)

    if not ood_chunks:
        return np.nan

    ood_all = np.concatenate(ood_chunks)
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_all))])
    scores = np.concatenate([id_scores, ood_all])
    try:
        return float(_finite_auroc(labels, scores))
    except Exception:
        return np.nan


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



# ── Plot 5: All methods combined — 1×3 (one panel per uncertainty type) ───────
def plot_combined_methods(experiment, sharey=False, save=True, normalize=False):
    """1×3 figure: each panel shows all available methods for one uncertainty type.

    normalize: if True, each method's curve (mean and SD band) is divided by the
    max of its mean curve across levels; the factor is shown in the legend.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd      = results[experiment]
    order   = ORDERS[experiment]
    xlabel  = XLABELS[experiment]
    u_types = ['epistemic_uncertainty', 'aleatoric_uncertainty', 'total_uncertainty']

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=sharey)
    fig.suptitle(f'{experiment}', fontsize=14)

    # Entropy only in total; TTA only in total and aleatoric.
    allowed_u_types = {
        'entropy': {'total_uncertainty'},
        'TTA':     {'aleatoric_uncertainty', 'total_uncertainty'},
    }

    for ax, u_type in zip(axes, u_types):
        m_list    = methods.get(u_type, methods['total_uncertainty'])
        m_list    = [m for m in m_list if u_type in allowed_u_types.get(m, {u_type})]
        available = [m for m in m_list if _method_dir(rd, m) is not None]
        for method in available:
            ys, sds = zip(*(_ood_mean_sd(rd, method, lv, u_type) for lv in order))
            name  = legend_map.get(method, method)
            label = name
            if normalize:
                ys, sds = np.asarray(ys, dtype=float), np.asarray(sds, dtype=float)
                factor  = np.nanmax(ys) if np.any(np.isfinite(ys)) else np.nan
                if np.isfinite(factor) and factor != 0:
                    ys, sds = ys / factor, sds / factor
                    label = f'{name} (max={factor:.3g})'
            _plot_band(ax, order, ys, sds, color=palette_dict.get(name), label=label, linewidth=1.5)
        ax.set_title(u_type.replace('_', ' ').title(), fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel('Normalized Uncertainty Score' if normalize else 'Uncertainty Score', fontsize=9)
        ax.tick_params(axis='x', rotation=45, labelsize=7)
        if normalize:
            ax.legend(fontsize=7)
    if not normalize:
        ax.legend(fontsize=7)

    plt.tight_layout()
    if save:
        suffix = '_normalized' if normalize else ''
        subfolder = 'normalized_plots' if normalize else 'not_normalized_plots'
        _save(fig, f'{subfolder}/combined_methods_{experiment}{suffix}.pdf')
    plt.show()


def _delta_run_values(rd, method, order, u_type):
    """Per-run delta (mean OOD uncertainty of each level - mean validation uncertainty),
    shape (n_runs, n_levels). Runs without valid_uncertainties.pkl are skipped."""
    method_path = _method_dir(rd, method)
    if method_path is None:
        return np.empty((0, len(order)))
    rows = []
    for run_dir in _run_dirs(method_path):
        id_path = run_dir / 'valid_uncertainties.pkl'
        if not id_path.exists():
            continue
        id_scores = _extract_uncertainty_array(load_pkl(id_path), method, u_type)
        if id_scores is None or not np.isfinite(id_scores).any():
            continue
        id_mean = np.nanmean(id_scores)
        row = []
        for lv in order:
            p = _level_pkl_path(run_dir, lv)
            arr = _extract_uncertainty_array(load_pkl(p), method, u_type) if p is not None else None
            row.append(np.nanmean(arr) - id_mean if arr is not None and np.isfinite(arr).any() else np.nan)
        rows.append(row)
    return np.asarray(rows, dtype=float).reshape(-1, len(order))


def plot_delta_methods(experiment, sharey=True, save=True):
    """1×3 figure in the style of plot_combined_methods: per uncertainty type, every method's
    delta = mean uncertainty of each OOD level - mean uncertainty of the validation set (ID).

    Deltas are computed per run and averaged (band = ± sd across runs). Each method's curve
    is divided by its largest absolute delta, so it lies in [-1, 1] with the sign kept
    (> 0: the level is more uncertain than ID). The factor is shown in the legend.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd      = results[experiment]
    if _is_per_level_layout(rd):
        print(f'{experiment} was run with one model per level (no shared ID set) — delta to ID is not defined.')
        return
    order   = ORDERS[experiment]
    xlabel  = XLABELS[experiment]
    u_types = ['epistemic_uncertainty', 'aleatoric_uncertainty', 'total_uncertainty']

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=sharey)
    fig.suptitle(f'{experiment}  —  uncertainty delta to validation set (normalized)', fontsize=14)

    for ax, u_type in zip(axes, u_types):
        m_list    = methods.get(u_type, methods['total_uncertainty'])
        available = [m for m in m_list if _method_dir(rd, m) is not None]
        for method in available:
            deltas = _delta_run_values(rd, method, order, u_type)
            if deltas.size == 0 or not np.isfinite(deltas).any():
                continue
            ys, sds = _mean_sd(deltas)
            name    = legend_map.get(method, method)
            factor  = np.nanmax(np.abs(ys))
            label   = name
            if np.isfinite(factor) and factor > 0:
                ys, sds = ys / factor, sds / factor
                label   = f'{name} (max |Δ|={factor:.3g})'
            _plot_band(ax, order, ys, sds, color=palette_dict.get(name), label=label, linewidth=1.5)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        #ax.set_ylim(-1.1, 1.1)
        ax.set_title(u_type.replace('_', ' ').title(), fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel('Normalized Δ uncertainty (OOD − ID)', fontsize=9)
        ax.tick_params(axis='x', rotation=45, labelsize=7)
        ax.legend(fontsize=7)

    plt.tight_layout()
    if save:
        _save(fig, f'delta_methods_{experiment}.pdf')
    plt.show()


# selected_classes order as used in training (ground_truth integers map to this list)
_ISIC_SELECTED_CLASSES = ["BCC", "SCCKA", "AKIEC", "NV", "BKL", "MEL"]
_NV_IDX = _ISIC_SELECTED_CLASSES.index("NV")  # 3

def isic_bin_plot(experiment, focus_label=None, save=True):
    """Grouped bar plot: total samples vs sick samples (label != NV) per age bin.

    focus_label: class name string to highlight instead of all non-NV classes.
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd        = results[experiment]
    order     = ORDERS[experiment]
    xlabel    = XLABELS[experiment]
    available = [m for m in methods['total_uncertainty'] if (rd / m).is_dir()]
    ref       = available[0] if available else None

    if ref is None:
        print('No method results found'); return

    # resolve focus_label to a class index if given
    if focus_label is not None and focus_label in _ISIC_SELECTED_CLASSES:
        sick_idx = _ISIC_SELECTED_CLASSES.index(focus_label)
        sick_label = focus_label
    else:
        sick_idx = None  # any non-NV
        sick_label = 'Sick (not NV)'

    totals, sicks = [], []
    for lv in order:
        p = _run_dirs(rd / ref)[0] / f'ood_uncertainty_{lv}.pkl'
        d  = load_pkl(p)
        gt = d.get('ground_truth')
        if gt is None:
            totals.append(0); sicks.append(0); continue
        gt = _to_np(gt).astype(int)
        totals.append(len(gt))
        if sick_idx is not None:
            sicks.append(int((gt == sick_idx).sum()))
        else:
            sicks.append(int((gt != _NV_IDX).sum()))

    x      = np.arange(len(order))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(order) * 0.9), 5))
    ax.bar(x - width / 2, totals, width, label='Total',      color='steelblue',  alpha=0.85)
    ax.bar(x + width / 2, sicks,  width, label=sick_label,   color='darkorange', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha='right')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Sample count')
    ax.set_title(f'{experiment}  —  Sample distribution by {xlabel.lower()}')
    ax.legend()
    plt.tight_layout()
    if save:
        _save(fig, f'isic_bin_{experiment}.pdf')
    plt.show()


def _nih_bin_counts(csv_path: Path, order: list, experiment: str) -> dict:
    """Count total and sick (not 'No Finding') samples per bin from NIH CSV."""
    df = pd.read_csv(csv_path)
    df["_age"] = (
        df["Patient Age"].astype(str).str.rstrip("Yy").str.strip()
        .pipe(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    )
    df["_no_finding"] = df["Finding Labels"].astype(str).str.strip() == "No Finding"

    if "age" in experiment:
        df["_bin"] = (df["_age"] // 10 * 10).apply(lambda x: f"age_{x}")
    elif "gender" in experiment:
        df["_bin"] = df["Patient Gender"].astype(str).str.strip()
    elif "disease" in experiment:
        def _count(s):
            parts = [p for p in str(s).split("|") if p.strip() and p.strip() != "No Finding"]
            return len(parts)
        df["_bin"] = df["Finding Labels"].apply(_count).apply(lambda c: f"disease_{c}")
    else:
        return {}

    totals    = df.groupby("_bin").size().to_dict()
    no_find   = df[df["_no_finding"]].groupby("_bin").size().to_dict()
    return {k: (totals.get(k, 0), totals.get(k, 0) - no_find.get(k, 0)) for k in order}


def _chex_bin_counts(csv_path: Path, order: list, experiment: str) -> dict:
    """Count total and sick (No Finding != 1) samples per bin from CheXpert CSV."""
    df = pd.read_csv(csv_path)
    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"].astype(str).str.lower() == "frontal"]
    df["_no_finding"] = df["No Finding"].fillna(0).astype(float) == 1.0

    if "age" in experiment:
        df["_bin"] = (pd.to_numeric(df["Age"], errors="coerce").fillna(0).astype(int) // 10 * 10).apply(
            lambda x: f"age_{x}")
    elif "gender" in experiment or "sex" in experiment:
        df["_bin"] = df["Sex"].astype(str).str.strip()
    else:
        return {}

    totals  = df.groupby("_bin").size().to_dict()
    no_find = df[df["_no_finding"]].groupby("_bin").size().to_dict()
    return {k: (totals.get(k, 0), totals.get(k, 0) - no_find.get(k, 0)) for k in order}


def _pkl_bin_counts(rd: Path, ref: str, order: list) -> dict:
    """Fallback: count total and sick (row_sum > 0) from pkl ground_truth (VinDr)."""
    out = {}
    for lv in order:
        p = _run_dirs(rd / ref)[0] / f'ood_uncertainty_{lv}.pkl'
        if not p.exists():
            out[lv] = (0, 0); continue
        d  = load_pkl(p)
        gt = d.get('ground_truth')
        if gt is None:
            out[lv] = (0, 0); continue
        gt = np.asarray(gt.detach().cpu().numpy() if hasattr(gt, 'detach') else gt)
        n  = gt.shape[0]
        sick = int((gt.sum(axis=1) > 0).sum()) if gt.ndim > 1 else int((gt > 0).sum())
        out[lv] = (n, sick)
    return out


def chest_bin_plot(experiment, data_root=None, save=True):
    """Grouped bar plot: total samples vs sick samples per subgroup bin.

    NIH:      loads Data_Entry_2017.csv; sick = Finding Labels is not 'No Finding'.
    CheXpert: loads valid.csv; sick = 'No Finding' column != 1.
    VinDr:    reads pkl ground_truth; sick = any positive label (row_sum > 0).
    """
    if experiment not in results:
        print(f'{experiment} not available'); return
    rd     = results[experiment]
    order  = ORDERS[experiment]
    xlabel = XLABELS[experiment]

    if data_root is None:
        # root = …/results, so parent is the workspace root
        data_root = root.parent / 'data'
    data_root = Path(data_root)

    exp = experiment.lower()
    counts: dict = {}

    if exp.startswith("nih"):
        csv_path = data_root / 'NIH' / 'Data_Entry_2017.csv'
        if csv_path.exists():
            counts = _nih_bin_counts(csv_path, order, exp)
        else:
            print(f'NIH CSV not found at {csv_path}; falling back to pkl')

    elif exp.startswith("chex"):
        csv_path = data_root / 'chexpert' / 'valid.csv'
        if csv_path.exists():
            counts = _chex_bin_counts(csv_path, order, exp)
        else:
            print(f'CheXpert CSV not found at {csv_path}; falling back to pkl')

    if not counts:
        # VinDr or CSV not available: fall back to pkl
        available = [m for m in methods['total_uncertainty'] if (rd / m).is_dir()]
        ref = available[0] if available else None
        if ref is None:
            print('No method results found'); return
        counts = _pkl_bin_counts(rd, ref, order)

    totals = [counts.get(lv, (0, 0))[0] for lv in order]
    sicks  = [counts.get(lv, (0, 0))[1] for lv in order]

    x     = np.arange(len(order))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(order) * 0.9), 5))
    ax.bar(x - width / 2, totals, width, label='Total', color='steelblue',  alpha=0.85)
    ax.bar(x + width / 2, sicks,  width, label='Sick',  color='darkorange', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha='right')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Sample count')
    ax.set_title(f'{experiment}  —  Sample distribution by {xlabel.lower()}')
    ax.legend()
    plt.tight_layout()
    if save:
        _save(fig, f'chest_bin_{experiment}.pdf')
    plt.show()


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
    for method in methods.get(u_type, methods['total_uncertainty']):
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


# ── Sanity check: classification performance ─────────────────────────────────
def _split_pkl_path(run_dir, split):
    """Pickle for the ID validation set ('ID') or one OOD level."""
    if split == 'ID':
        p = run_dir / 'valid_uncertainties.pkl'
        return p if p.exists() else None
    return _level_pkl_path(run_dir, split)


def _labels_and_preds(d):
    """Ground truth and hard predictions of one pickle, as (gt, pred, is_multilabel).

    Single-label: 1-D integer class ids. Multi-label (ground truth is an (N, C>1) multi-hot matrix):
    (N, C) 0/1 matrices. A method that stored 1-D predicted_labels for a multi-label task (e.g. TTA)
    is thresholded from its probabilities at 0.5 instead."""
    def raw(v):
        return np.asarray(v.detach().cpu().numpy() if hasattr(v, 'numpy') else v)

    gt = raw(d['ground_truth'])
    if gt.ndim == 2 and gt.shape[1] > 1:
        pred = raw(d['predicted_labels'])
        if pred.ndim != 2:
            pred = raw(d['predictions']) > 0.5
        return gt.astype(int), pred.astype(int), True
    return _to_np(d['ground_truth']).astype(int), _to_np(d['predicted_labels']).astype(int), False


def _multilabel_metrics(gt, pred):
    """Subset accuracy (all labels of a sample right), per-label balanced accuracy and F1, macro-averaged."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    bal = np.mean([balanced_accuracy_score(gt[:, c], pred[:, c]) for c in range(gt.shape[1])])
    return {
        'Accuracy': float(np.mean((gt == pred).all(axis=1))),
        'Balanced accuracy': float(bal),
        'Macro F1': f1_score(gt, pred, average='macro', zero_division=0),
    }


def classification_sanity_check(experiment, save=True):
    """How well does each method predict the true classes, on the ID set and on every OOD level?

    Reports accuracy, balanced accuracy and macro-F1 per method/split (mean ± sd over runs), next to
    a majority-class baseline (always predicting the most frequent true class of that split).
    Methods at or below the baseline are not learning anything useful, and their uncertainties
    should be interpreted with care.
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]
    splits = ['ID'] + ORDERS[experiment]

    rows, baseline = [], {}
    for method in methods['total_uncertainty']:
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue
        for run_dir in _run_dirs(mdir):
            for split in splits:
                p = _split_pkl_path(run_dir, split)
                if p is None:
                    continue
                d = load_pkl(p)
                gt, pred, multilabel = _labels_and_preds(d)
                if multilabel:
                    scores = _multilabel_metrics(gt, pred)
                else:
                    scores = {
                        'Accuracy': accuracy_score(gt, pred),
                        'Balanced accuracy': balanced_accuracy_score(gt, pred),
                        'Macro F1': f1_score(gt, pred, average='macro', zero_division=0),
                    }
                rows.append({
                    'Method': legend_map.get(method, method), 'Run': run_dir.name, 'Split': split, 'N': len(gt),
                    **scores,
                })
                if split not in baseline:
                    if multilabel:
                        # Predict the most frequent value of every label
                        majority = (gt.mean(axis=0) > 0.5).astype(int)
                        baseline[split] = _multilabel_metrics(gt, np.tile(majority, (len(gt), 1)))
                    else:
                        majority = np.bincount(gt).argmax()
                        baseline[split] = {
                            'Accuracy': np.mean(gt == majority),
                            'Balanced accuracy': 1 / len(np.unique(gt)),
                            'Macro F1': f1_score(gt, np.full_like(gt, majority), average='macro', zero_division=0),
                        }

    if not rows:
        print(f'No classification results found for {experiment}'); return
    res = pd.DataFrame(rows)
    splits = [s for s in splits if s in baseline]
    metrics = ['Accuracy', 'Balanced accuracy', 'Macro F1']

    # Table: mean over runs, one column per split, majority baseline as the last row
    table = (res.groupby(['Method', 'Split'])[metrics].mean().reset_index()
                .pivot(index='Method', columns='Split', values=metrics))
    table = table.reindex(columns=pd.MultiIndex.from_product([metrics, splits]))
    table.loc['Majority baseline'] = [baseline[s][m] for m in metrics for s in splits]
    try:
        from IPython.display import display
        display(table.round(3))
    except ImportError:
        print(table.round(3))

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), sharey=True)
    for ax, metric in zip(axes, metrics):
        for label, g in res.groupby('Method'):
            per_run = g.pivot(index='Run', columns='Split', values=metric).reindex(columns=splits)
            mean, sd = _mean_sd(per_run.values)
            _plot_band(ax, splits, mean, sd, color=palette_dict.get(label), label=label, marker='o')
        ax.plot(splits, [baseline[s][metric] for s in splits], 'k--', label='Majority baseline')
        ax.set_title(metric)
        ax.set_xlabel(XLABELS.get(experiment, 'Split'))
        ax.tick_params(axis='x', rotation=45)
    axes[0].set_ylabel('Score')
    axes[0].set_ylim(0, 1)
    axes[-1].legend(loc='best', fontsize=7)
    fig.suptitle(f'Classification sanity check — {experiment}')
    plt.tight_layout()
    if save:
        _save(fig, f'classification_sanity_{experiment}.pdf')
    plt.show()
    return res


def plot_confusion_matrices(experiment, split='ID', normalize=True, save=True):
    """Confusion matrix per method for one split ('ID' or an OOD level), pooled over runs.
    Rows are true classes, columns predicted classes; with normalize=True each row sums to 1 (recall).
    For multi-label experiments each row is one label and the columns are TN, FP, FN, TP
    (as fractions of that label's samples when normalize=True)."""
    from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix

    if experiment not in results:
        print(f'{experiment} not available'); return
    rd = results[experiment]

    cms, multilabel = {}, False
    for method in methods['total_uncertainty']:
        mdir = _method_dir(rd, method)
        if mdir is None:
            continue
        gts, preds, n_classes = [], [], None
        for run_dir in _run_dirs(mdir):
            p = _split_pkl_path(run_dir, split)
            if p is None:
                continue
            d = load_pkl(p)
            gt, pred, multilabel = _labels_and_preds(d)
            gts.append(gt)
            preds.append(pred)
            n_classes = np.asarray(d['predictions']).shape[-1]
        if gts:
            if multilabel:
                per_label = multilabel_confusion_matrix(np.concatenate(gts), np.concatenate(preds))
                cm = per_label.reshape(len(per_label), 4)  # TN, FP, FN, TP
                if normalize:
                    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            else:
                cm = confusion_matrix(np.concatenate(gts), np.concatenate(preds), labels=range(n_classes))
                if normalize:
                    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            cms[legend_map.get(method, method)] = cm

    if not cms:
        print(f'No {split} results found for {experiment}'); return
    n_classes = next(iter(cms.values())).shape[0]
    if multilabel:
        class_names = [f'label {i}' for i in range(n_classes)]
        col_names = ['TN', 'FP', 'FN', 'TP']
    else:
        class_names = _ISIC_SELECTED_CLASSES if experiment.startswith('isic') and n_classes == len(_ISIC_SELECTED_CLASSES) \
            else [str(i) for i in range(n_classes)]
        col_names = class_names

    ncols = min(4, len(cms))
    nrows = int(np.ceil(len(cms) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.8 * nrows), squeeze=False)
    for ax, (label, cm) in zip(axes.flat, cms.items()):
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues', cbar=False,
                    vmin=0, vmax=1 if normalize else None, xticklabels=col_names, yticklabels=class_names, ax=ax)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Outcome' if multilabel else 'Predicted')
        ax.set_ylabel('Label' if multilabel else 'True')
    for ax in axes.flat[len(cms):]:
        ax.axis('off')
    fig.suptitle(f'Confusion matrices — {experiment} ({split})')
    plt.tight_layout()
    if save:
        _save(fig, f'confusion_{experiment}_{split}.pdf')
    plt.show()
