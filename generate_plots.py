"""Generate all result plots. Edit EXPERIMENTS (experiment -> results date) and run:

    python generate_plots.py

Figures are saved to plots_updated/{1_window,2_window,3_window,performance,dominant_rank}/. Experiments that are
missing or fail are skipped and listed at the end.
"""
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.utils import visuals as v

# ── Define all experiments with the date folder of their results here ─────────
EXPERIMENTS = {
    # ISIC
    'isic_age':         '2026-10-19',
    'isic_skin_tone':   '2026-10-19',

    'isic_resolution':  '2026-12-02',

    # MNIST
    'mnist_blur':       '2026-10-19',
    'mnist_fracture':   '2026-10-19',

    # NIH
    'nih_age':          '2026-10-30',
    'nih_disease':      '2026-10-30',

    # CheXpert
    'chexpert_age':     '2026-10-29',
    'chexpert_disease': '2026-11-01',
    'chexpert_amb':     '2026-10-31',
    # VinDr
    'vin_disease':      '2026-10-31',
    'vin_amb':          '2026-10-30',
}

# Experiments without OOD levels (two ambiguity groups) have no 3-window or prediction plots.
AMB_EXPERIMENTS = [e for e in EXPERIMENTS if e.endswith('_amb')]
LEVEL_EXPERIMENTS = [e for e in EXPERIMENTS if e not in AMB_EXPERIMENTS]

# Which uncertainty type is shown for each experiment in the 1- and 2-window plots:
#   epistemic: fracture, age, skin_tone, disease      aleatoric: blur, amb, resolution
OUT_DIR = Path(__file__).resolve().parent / 'plots_updated'

failed = []


def run(name, subdir, fn, *args, **kwargs):
    v.SAVE_SUBDIR = subdir
    try:
        fn(*args, **kwargs)
    except Exception:
        failed.append(name)
        print(f'!! {name} failed')
        traceback.print_exc()
    finally:
        plt.close('all')


v.PLOTS_DIR = OUT_DIR

# TEMPORARY: leave these methods out of every plot (clear the set to bring them back)
EXCLUDE_METHODS = {'het_xl'}
for _u_type, _m_list in v.methods.items():
    v.methods[_u_type] = [m for m in _m_list if m not in EXCLUDE_METHODS]
v.load_results(date_overrides=EXPERIMENTS, experiments=list(EXPERIMENTS))

# 2_window: epistemic uncertainty of two experiments side by side
for dataset in v.PAIRS:
    run(f'plot_uncertainty_pair_{dataset}', '2_window', v.plot_uncertainty_pair, dataset, u_type='epistemic_uncertainty')

# 1_window: aleatoric uncertainty of the aleatoric experiments (blur, resolution, amb); fracture is epistemic
DATASET_TITLES = {'mnist': 'MNIST', 'isic': 'MILK', 'chexpert': 'CheXpert', 'nih': 'NIH', 'vin': 'VinDr'}
for exp in ['mnist_blur', 'isic_resolution'] + AMB_EXPERIMENTS:
    if exp in EXPERIMENTS:
        run(f'plot_uncertainty_single[{exp}]', '1_window', v.plot_uncertainty_single, exp,
            u_type='aleatoric_uncertainty', title=DATASET_TITLES[exp.split('_')[0]])

run('plot_uncertainty_single[mnist_fracture]', '1_window', v.plot_uncertainty_single, 'mnist_fracture',
    u_type='epistemic_uncertainty', title='MNIST')

# performance: one window with the  prediction AUROC per level experiment
# (each experiment shows the methods listed in v.methods for its uncertainty type)
ALEATORIC_LEVEL_EXPERIMENTS = ('blur', 'resolution')
for exp in LEVEL_EXPERIMENTS:
    u_type = 'aleatoric_uncertainty' if exp.endswith(ALEATORIC_LEVEL_EXPERIMENTS) else 'epistemic_uncertainty'
    excl = [m for m in v.ALL_METHODS if m not in v.methods[u_type]]
    run(f'plot_prediction_auroc[{exp}]', 'performance', v.plot_prediction_auroc, exp, average='weighted',
        exclude=excl)

# performance of the ambiguity task: ambiguity-detection AUROC (aleatoric)
for exp in AMB_EXPERIMENTS:
    run(f'plot_ambiguity_auroc[{exp}]', 'performance', v.plot_ambiguity_auroc, exp)
    # prediction AUROC of the not-ambiguous vs ambiguous images, against the majority-vote class
    run(f'plot_ambiguity_prediction_auroc[{exp}]', 'performance', v.plot_ambiguity_prediction_auroc, exp,
        average='weighted', header=DATASET_TITLES[exp.split('_')[0]])

# performance: one misclassification-detection bar plot per dataset, computed on the clean (ID)
# validation set (valid_uncertainties.pkl) of one plain experiment of that dataset
MISCLS_EXPERIMENTS = {
    'MILK':     'isic_age',
    'MNIST':    'mnist_fracture',
    'CheXpert': 'chexpert_disease',
    'VinDr':    'vin_disease',
    'NIH':      'nih_disease',
}
MISCLS_AVAILABLE = {n: e for n, e in MISCLS_EXPERIMENTS.items() if e in EXPERIMENTS}
# MNIST in its own table, all other datasets together
run('miscls_auroc_table[MNIST]', 'performance', v.miscls_auroc_table,
    {n: e for n, e in MISCLS_AVAILABLE.items() if n == 'MNIST'}, 'misclassification_auroc_table_mnist')
run('miscls_auroc_table[other]', 'performance', v.miscls_auroc_table,
    {n: e for n, e in MISCLS_AVAILABLE.items() if n != 'MNIST'}, 'misclassification_auroc_table_other')

# dominant_rank: share of samples where aleatoric / epistemic dominates, per OOD level
for exp in LEVEL_EXPERIMENTS:
    run(f'plot_dominant_rank_per_level[{exp}]', 'dominant_rank', v.plot_dominant_rank_per_level, exp)

print(f'\nDone. Plots in {OUT_DIR}.' + (f' Failed: {failed}' if failed else ' All plots generated.'))
