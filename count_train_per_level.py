"""Number of train / val / test images per OOD level, rebuilt from the exact config of a finished run.

Run it where the data lives (the cluster), from the repo root, with one or more result dirs:

    python count_train_per_level.py results/2026-10-29/chexpert_age results/2026-10-30/nih_age

For every run dir it reads <run_dir>/.hydra/config.yaml (the config the run actually used: seed, split
fractions, subgroup settings), rebuilds the same split with the same code as run_experiment.py, applies the
level slicing to the train and val frames as well as to the test frame, and writes

    <run_dir>/level_counts.json      {"age_20": {"train": 4301, "val": 1422, "test": 1436}, ...}

Only metadata CSVs are read, no images, so it runs in seconds on a login node.

Check: the "test" counts must equal the sizes of the saved ood_uncertainty_<level>.pkl files (printed as
"pkl"). If they differ, the split code has changed since the run and the train counts cannot be trusted.

Supported: chest (chexpert / nih / vin) subgroup experiments and ISIC subgroup experiments
(age, skin_tone, hair, drop, ink). Not meaningful for MNIST, ISIC resolution or ambiguity runs (every level
is the same images, or there are no levels), and not done for ISIC pc1 (needs the images).

Options:
    --data-root PATH   override data.root (only needed if ${hydra:runtime.cwd} differs from where you run)
"""
import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

ISIC_SUBGROUPS = {'age', 'skin_tone', 'hair', 'drop', 'ink'}
CHEST_SUBGROUPS = {'by_gender', 'by_age', 'by_age_fine', 'by_disease_count'}


def load_run_config(run_dir: Path, data_root: str | None):
    cfg = OmegaConf.load(run_dir / '.hydra' / 'config.yaml')
    # ${hydra:runtime.cwd} cannot be resolved outside a Hydra app: replace it with the repo root
    root = data_root or str(Path.cwd() / 'data')
    if 'data' in cfg and 'root' in cfg.data:
        cfg.data.root = root
    return cfg


def chest_counts(cfg):
    from src.datasets.chest import build_chest_subgroup_slices
    from src.experiments.datasets.chest_adapter import _get_defaults, _read_dataset_table, _split_by_patient

    pattern = str(cfg.experiment.distortion_pattern)
    if pattern not in CHEST_SUBGROUPS:
        raise ValueError(f'chest pattern {pattern!r} has no subgroup levels')
    defaults = _get_defaults(cfg)
    train_df, val_df, test_df = _split_by_patient(cfg, _read_dataset_table(cfg))
    kw = dict(
        age_lower=int(cfg.dataset.get('age_lower', 50)),
        age_upper=int(cfg.dataset.get('age_upper', 70)),
        age_bin_size=int(cfg.dataset.get('age_bin_size', 10)),
        disease_count_threshold=int(cfg.dataset.get('disease_count_threshold',
                                                    defaults['disease_count_threshold'])),
    )
    return {split: {k: len(v) for k, v in build_chest_subgroup_slices(df, pattern, **kw).items()}
            for split, df in (('train', train_df), ('val', val_df), ('test', test_df))}


def isic_counts(cfg):
    from src.datasets.isic import build_isic_subgroup_slices
    from src.experiments.datasets.isic_adapter import _read_merged_table, _split_kfold, _split_single

    pattern = str(cfg.experiment.distortion_pattern)
    if pattern not in ISIC_SUBGROUPS:
        raise ValueError(f'ISIC pattern {pattern!r} has no subgroup levels with a training count')
    merged = _read_merged_table(cfg)
    split = _split_kfold if cfg.dataset.get('cv', {}).get('enabled', False) else _split_single
    train_df, val_df, test_df = split(cfg, merged)
    return {name: {k: len(v) for k, v in build_isic_subgroup_slices(df, pattern).items()}
            for name, df in (('train', train_df), ('val', val_df), ('test', test_df))}


def saved_level_sizes(run_dir: Path):
    """Size of every saved level pickle of one method (to check the rebuilt split matches the run)."""
    from src.utils.visuals import load_pkl
    for mdir in sorted(p for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith('.')):
        pkls = list(mdir.glob('ood_uncertainty_*.pkl')) or list(mdir.glob('run_*/ood_uncertainty_*.pkl'))
        if pkls:
            seen = {}
            for p in pkls:
                lv = p.stem.removeprefix('ood_uncertainty_')
                if lv not in seen:
                    seen[lv] = len(load_pkl(p)['ground_truth'])
            return seen
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dirs', nargs='+', type=Path)
    ap.add_argument('--data-root', default=None)
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        print(f'\n== {run_dir}')
        try:
            cfg = load_run_config(run_dir, args.data_root)
            name = str(cfg.dataset.name).lower()
            counts = isic_counts(cfg) if name == 'isic' else chest_counts(cfg)
        except Exception as e:
            print(f'!! skipped: {e!r}')
            continue

        pkl = saved_level_sizes(run_dir)
        levels = list(dict.fromkeys([*counts['test'], *counts['train']]))
        out, mismatch = {}, []
        print(f'{"level":>14} {"train":>7} {"val":>6} {"test":>6} {"pkl":>6}')
        for lv in levels:
            row = {s: counts[s].get(lv, 0) for s in ('train', 'val', 'test')}
            if lv in pkl:
                row['pkl'] = pkl[lv]
                if pkl[lv] != row['test']:
                    mismatch.append(lv)
            out[lv] = row
            print(f'{lv:>14} {row["train"]:>7} {row["val"]:>6} {row["test"]:>6} {row.get("pkl", "-"):>6}')

        if not pkl:
            print('(no saved level pickles found to check against)')
        elif mismatch:
            print(f'!! test counts differ from the saved pickles for {mismatch}: '
                  'the split code or config changed since this run; do not trust these train counts')
        else:
            print('OK: test counts match the saved pickles')
        (run_dir / 'level_counts.json').write_text(json.dumps(out, indent=2))
        print(f'Saved → {run_dir / "level_counts.json"}')


if __name__ == '__main__':
    main()
