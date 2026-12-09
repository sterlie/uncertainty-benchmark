"""Correlation table: how the uncertainty types relate to each other, to performance and to representation.

    python generate_correlation_table.py

All correlations are Pearson's r on the uncertainty scores themselves (not their ranks).

  r(EU, AU)      Sample level. Per-sample epistemic vs. aleatoric uncertainty, pooled over every level of
                   the experiment. High = the method does not really disentangle the two.
  r(U, perf)     Level level. Mean uncertainty (TU / AU / EU) of each level vs. that level's prediction
                   AUROC (prevalence-weighted OvR). Negative = uncertainty rises where the model does worse.
  r(EU, repr)    Level level. Mean epistemic uncertainty of each level vs. how represented that subgroup
                   is in training: log(number of training images in the level), read from
                   <results dir>/level_counts.json (made by count_train_per_level.py on the cluster). If that
                   file is missing, log(test-set size of the level) is used as a proxy and a warning printed.
                   Negative = less data -> more epistemic uncertainty (the expected behaviour).
                   Only for natural subgroups (age, skin tone, disease count): synthetic shifts (blur,
                   fracture, resolution) have equal-size levels and no meaningful representation.

Level-level correlations use few points (4-12 levels); n is reported. Ambiguity experiments have only two
groups, so only r(EU, AU) is computed for them. With several runs, r is computed per run and averaged.

Outputs in plots_updated/tables/: correlation_per_method.csv (every method), correlation_table.csv and
correlation_table.tex (median over methods per experiment, with the min-max range over methods).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from src.utils import visuals as v

warnings.filterwarnings('ignore')

# Same experiment -> results date as generate_plots.py
EXPERIMENTS = {
    'isic_age':         '2026-10-19',
    'isic_skin_tone':   '2026-10-19',
    'isic_resolution':  '2026-12-02',
    'mnist_blur':       '2026-10-19',
    'mnist_fracture':   '2026-10-19',
    'nih_age':          '2026-10-30',
    'nih_disease':      '2026-10-30',
    'chexpert_age':     '2026-10-29',
    'chexpert_disease': '2026-11-01',
    'chexpert_amb':     '2026-10-31',
    'vin_amb':          '2026-10-30',
}
# Experiments whose levels are natural subgroups with unequal representation in training
REPRESENTATION_EXPERIMENTS = {'isic_age', 'isic_skin_tone', 'nih_age', 'nih_disease',
                              'chexpert_age', 'chexpert_disease'}
# Levels with fewer samples than this are left out of the level-level correlations (noisy means/AUROCs)
MIN_LEVEL_SIZE = 20
METHODS = [m for m in v.ALL_METHODS]  # het_xl is already left out of ALL_METHODS
U_TYPES = {'TU': 'total_uncertainty', 'AU': 'aleatoric_uncertainty', 'EU': 'epistemic_uncertainty'}
OUT_DIR = Path(__file__).resolve().parent / 'plots_updated' / 'tables'


def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.ptp(x[mask]) == 0 or np.ptp(y[mask]) == 0:
        return np.nan
    return float(pearsonr(x[mask], y[mask]).statistic)


def _uncertainty(d, method, key):
    """Per-sample uncertainty of one type (None if the method does not provide it)."""
    if key not in ('TU',) and method == 'entropy':
        return None  # entropy only gives total uncertainty
    if method not in v.methods[U_TYPES[key]]:
        return None
    return v._extract_uncertainty_array(d, method, U_TYPES[key])


def _train_counts(experiment):
    """Training images per level from level_counts.json (None if it has not been made yet)."""
    p = v.results[experiment] / 'level_counts.json'
    if not p.exists():
        return None
    return {lv: c['train'] for lv, c in json.loads(p.read_text()).items()}


_warned = set()


def _run_correlations(run_dir, method, experiment):
    """All correlations for one run of one method (None if the run has no results)."""
    if experiment.endswith('_amb'):
        # Ambiguity task: one pickle with all images; only r(EU, AU) is meaningful (two groups)
        p = run_dir / 'amb_task_results.pkl'
        if not p.exists():
            return None
        res = v.load_pkl(p)
        eu = [_uncertainty(r, method, 'EU') for r in res]
        au = [_uncertainty(r, method, 'AU') for r in res]
        if any(x is None for x in eu + au):
            return {'r(EU,AU)': np.nan, 'n_levels': 2}
        return {'r(EU,AU)': _pearson(np.concatenate(eu), np.concatenate(au)), 'n_levels': 2}

    levels = [lv for lv in v.ORDERS[experiment] if v._level_pkl_path(run_dir, lv) is not None]
    if not levels:
        return None
    eu_all, au_all = [], []
    level_rows = []
    for lv in levels:
        d = v.load_pkl(v._level_pkl_path(run_dir, lv))
        u = {k: _uncertainty(d, method, k) for k in U_TYPES}
        if u['EU'] is not None and u['AU'] is not None:
            eu_all.append(u['EU']); au_all.append(u['AU'])
        n = len(d['ground_truth'])
        auroc, _ = v._prediction_auroc(d, average='weighted')
        level_rows.append({'level': lv, 'n': n, 'perf': auroc,
                           **{k: (np.nanmean(a) if a is not None else np.nan) for k, a in u.items()}})

    out = {'r(EU,AU)': _pearson(np.concatenate(eu_all), np.concatenate(au_all)) if eu_all else np.nan}
    lv_df = pd.DataFrame(level_rows)
    is_amb = experiment.endswith('_amb')
    lv_df = lv_df[lv_df['n'] >= MIN_LEVEL_SIZE]
    for k in U_TYPES:
        out[f'r({k},perf)'] = np.nan if is_amb else _pearson(lv_df[k], lv_df['perf'])
    train = _train_counts(experiment)
    if train is None:
        if experiment in REPRESENTATION_EXPERIMENTS and experiment not in _warned:
            print(f'-- {experiment}: no level_counts.json, using test-set size as representation proxy')
            _warned.add(experiment)
        repr_ = lv_df['n']
    else:
        repr_ = lv_df['level'].map(train).astype(float)
    out['r(EU,repr)'] = (_pearson(lv_df['EU'], np.log(repr_.where(repr_ > 0)))
                           if experiment in REPRESENTATION_EXPERIMENTS else np.nan)
    out['n_levels'] = len(lv_df)
    return out


def per_method_table():
    v.load_results(date_overrides=EXPERIMENTS, experiments=list(EXPERIMENTS))
    rows = []
    for exp, rd in v.results.items():
        if not rd.exists():
            print(f'!! {exp}: {rd} missing'); continue
        for method in METHODS:
            mdir = v._method_dir(rd, method)
            if mdir is None:
                continue
            try:
                runs = [r for r in (_run_correlations(rd_, method, exp) for rd_ in v._run_dirs(mdir)) if r]
            except Exception as e:
                print(f'!! {exp}/{method}: {e!r}'); continue
            if not runs:
                print(f'-- {exp}/{method}: no results, skipped'); continue
            rows.append({'experiment': exp, 'method': v.legend_map.get(method, method),
                         **pd.DataFrame(runs).mean().to_dict()})
    return pd.DataFrame(rows)


COLS = ['r(EU,AU)', 'r(TU,perf)', 'r(AU,perf)', 'r(EU,perf)', 'r(EU,repr)']


def summary_table(df):
    """Median over methods, with the min-max range over methods."""
    def fmt(s):
        s = s.dropna()
        if s.empty:
            return '--'
        return f'{s.median():+.2f} [{s.min():+.2f}, {s.max():+.2f}]'
    tab = df.groupby('experiment', sort=False)[COLS].agg(fmt)
    tab['n_levels'] = df.groupby('experiment', sort=False)['n_levels'].max().astype(int)
    return tab


if __name__ == '__main__':
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = per_method_table()
    df['n_levels'] = df['n_levels'].round().astype('Int64')
    df.round(3).to_csv(OUT_DIR / 'correlation_per_method.csv', index=False)
    # Same table for spreadsheet apps with a comma-decimal region (e.g. Danish Numbers / Excel)
    df.round(3).to_csv(OUT_DIR / 'correlation_per_method_dk.csv', index=False, sep=';', decimal=',')
    tab = summary_table(df)
    tab.to_csv(OUT_DIR / 'correlation_table.csv')
    latex_cols = {'r(EU,AU)': r'$r(\mathrm{EU},\mathrm{AU})$',
                  'r(TU,perf)': r'$r(\mathrm{TU},\mathrm{perf})$',
                  'r(AU,perf)': r'$r(\mathrm{AU},\mathrm{perf})$',
                  'r(EU,perf)': r'$r(\mathrm{EU},\mathrm{perf})$',
                  'r(EU,repr)': r'$r(\mathrm{EU},\mathrm{repr})$',
                  'n_levels': r'$n_\mathrm{levels}$'}
    tab.rename(columns=latex_cols).to_latex(OUT_DIR / 'correlation_table.tex', escape=False)
    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 200)
    print(df.round(2).to_string(index=False))
    print()
    print(tab.to_string())
    print(f'\nSaved → {OUT_DIR}')
