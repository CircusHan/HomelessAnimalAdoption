"""Validation-only sensitivity to incomplete 90-day follow-up in candidate training.

The original experiment is unchanged. This diagnostic uses frozen settings and
compares all 2023 training admissions with the subset admitted at least 90 days
before the training observation cutoff. It does not use test rows, labels or
predictions for fitting, model selection or evaluation. Restricting admission
dates also changes sample size and seasonal composition, so differences are not
the isolated causal effect of censoring correction.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from research.competing import CensoringKM, horizon_target, observed
from research.cpu_survival import TabularFeatures, train_net, predict_rates, rates_to_probabilities
from research.notebook_model_export import scores, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 90
TRAIN_CUTOFF = '2024-01-01'
VALIDATION_CUTOFF = '2025-01-01'
DEVELOPMENT_SPLITS = ('train', 'validation')
SETTINGS = {
    'logistic': {'C': 0.1, 'max_iter': 1000},
    'hist_boost': {'max_iter': 150, 'max_leaf_nodes': 15, 'min_samples_leaf': 50,
                   'learning_rate': 0.06, 'l2_regularization': 1.0,
                   'early_stopping': False, 'random_state': 0},
    'nn_tabular_raw': {'width': 64, 'seed': 0, 'epochs': 28},
}


def mature_training(frame, cutoff=TRAIN_CUTOFF, horizon=HORIZON):
    """Choose by admission time alone, never by whether an early outcome occurred."""
    last_admission = pd.Timestamp(cutoff) - pd.Timedelta(days=horizon)
    return frame.loc[frame.intake_time.le(last_admission)].reset_index(drop=True)


def load_development(data_path, manifest_path, audit_path):
    """Hash-check source, then retain only train/validation rows while streaming."""
    audit = json.loads(Path(audit_path).read_text())
    hashes = {'data_sha256': sha256(data_path), 'manifest_sha256': sha256(manifest_path)}
    if hashes['data_sha256'] != audit['files']['episodes.csv.gz']['sha256']:
        raise ValueError('Frozen data hash mismatch')
    if hashes['manifest_sha256'] != audit['files']['split_manifest.csv.gz']['sha256']:
        raise ValueError('Frozen manifest hash mismatch')
    manifest = pd.read_csv(manifest_path, usecols=['animal_id', 'split'], dtype='string')
    manifest = manifest.loc[manifest.split.isin(DEVELOPMENT_SPLITS)]
    if manifest.animal_id.isna().any() or manifest.animal_id.duplicated().any():
        raise ValueError('Invalid development identifiers')
    ids = set(manifest.animal_id)
    columns = ['animal_id', 'primary_eligible', 'intake_time', 'end_time', 'outcome_type',
               'duration_days', 'animal_type', 'breed', 'color', 'sex', 'neuter',
               'sido', 'age_years', 'weight_kg', 'under_60d', 'care_name']
    chunks = []
    for chunk in pd.read_csv(data_path, usecols=columns, dtype={'animal_id': 'string'},
                             chunksize=50000, low_memory=False):
        chunks.append(chunk.loc[chunk.animal_id.isin(ids)].copy())
    data = pd.concat(chunks, ignore_index=True)
    if data.animal_id.duplicated().any() or set(data.animal_id) != ids:
        raise ValueError('Development source and manifest do not align')
    data['split'] = manifest.set_index('animal_id').loc[data.animal_id, 'split'].to_numpy()
    data['intake_time'] = pd.to_datetime(data.intake_time)
    data['end_time'] = pd.to_datetime(data.end_time)
    if not data.primary_eligible.astype(str).str.lower().eq('true').all():
        raise ValueError('Ineligible development row')
    parts = {key: data.loc[data.split.eq(key)].reset_index(drop=True) for key in DEVELOPMENT_SPLITS}
    for key, frame in parts.items():
        if len(frame) != audit['split']['counts'][key]:
            raise ValueError('Development row count mismatch')
    return parts, hashes


def cohort_summary(frame, cutoff):
    t, event = observed(frame, cutoff)
    km = CensoringKM().fit(t, event)
    _, weights = horizon_target(t, event, HORIZON, km)
    return {
        'n': len(frame), 'first_admission': str(frame.intake_time.min().date()),
        'last_admission': str(frame.intake_time.max().date()), 'observation_cutoff': cutoff,
        'unknown_90': int((weights == 0).sum()), 'g90_before': float(km.at(HORIZON, before=True)),
        'positive_weight_min': float(weights[weights > 0].min()), 'weight_max': float(weights.max()),
        'month_counts': {str(k): int(v) for k, v in frame.intake_time.dt.month.value_counts().sort_index().items()},
    }


def run(args):
    started = time.monotonic()
    paths = ['research/notebook_censoring_sensitivity.py', 'research/notebook_model_export.py',
             'research/cpu_survival.py', 'research/competing.py']
    code_hashes = {p: sha256(ROOT / p) for p in paths}
    parts, hashes = load_development(args.data, args.manifest, args.audit)
    validation = parts['validation']
    vt, ve = observed(validation, VALIDATION_CUTOFF)
    yv, wv = horizon_target(vt, ve, HORIZON, CensoringKM().fit(vt, ve))
    cohorts = {'all_2023': parts['train'], 'mature_90': mature_training(parts['train'])}
    rows, summaries, histories = [], [], []
    torch.set_num_threads(args.threads)
    for cohort, frame in cohorts.items():
        summary = dict(cohort=cohort, **cohort_summary(frame, TRAIN_CUTOFF))
        features = TabularFeatures().fit(frame)
        x, xv = features.transform(frame), features.transform(validation)
        summary['feature_count'] = x.shape[1]
        summaries.append(summary)
        t, event = observed(frame, TRAIN_CUTOFF)
        y, w = horizon_target(t, event, HORIZON, CensoringKM().fit(t, event))
        for name in SETTINGS:
            fit_start = time.monotonic()
            if name == 'nn_tabular_raw':
                model, history, _ = train_net(x, t, event, **SETTINGS[name])
                pred = rates_to_probabilities(predict_rates(model, xv), [HORIZON])[:, 0, 1]
                histories.extend(dict(cohort=cohort, model=name, **entry) for entry in history)
            else:
                constructor = LogisticRegression if name == 'logistic' else HistGradientBoostingClassifier
                model = constructor(**SETTINGS[name]).fit(x, y, sample_weight=w)
                pred = model.predict_proba(xv)[:, 1]
            row = dict(cohort=cohort, model=name, train_n=len(frame),
                       evaluation_split='validation', **scores(yv, pred, wv),
                       elapsed_seconds=time.monotonic() - fit_start)
            rows.append(row)
            print({'stage': 'sensitivity', 'cohort': cohort, 'model': name,
                   'validation_brier': row['brier'], 'train_n': len(frame)}, flush=True)
    if sha256(args.data) != hashes['data_sha256'] or sha256(args.manifest) != hashes['manifest_sha256']:
        raise ValueError('Frozen inputs changed during diagnostic')
    if any(sha256(ROOT / p) != h for p, h in code_hashes.items()):
        raise ValueError('Diagnostic implementation changed during execution')
    differences = []
    for model in SETTINGS:
        full = next(r for r in rows if r['model'] == model and r['cohort'] == 'all_2023')
        mature = next(r for r in rows if r['model'] == model and r['cohort'] == 'mature_90')
        differences.append({'model': model, 'delta_brier_mature_minus_all': mature['brier'] - full['brier'],
                            'delta_auc_mature_minus_all': mature['auc'] - full['auc']})
    report = {
        'schema_version': 'science-sensitivity-v1',
        'meta': dict(experiment='notebook90-censoring-sensitivity-v1', **hashes,
                     generated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                     horizon=HORIZON, elapsed_seconds=time.monotonic() - started,
                     source_sha256=code_hashes, python=platform.python_version(),
                     numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__,
                     threads=args.threads),
        'protocol': {
            'evaluation_split': 'validation', 'test_evaluated': False,
            'parameter_search_performed': False,
            'settings_origin': 'Frozen settings selected in the original notebook experiment; reused here without retuning.',
            'mature_admission_max': str((pd.Timestamp(TRAIN_CUTOFF) - pd.Timedelta(days=HORIZON)).date()),
            'preprocessing': 'A separate preprocessor is fitted only on each training cohort; identical validation rows.',
            'neural_comparison': 'One seed (0), fixed 28 epochs, no validation early stopping; not the original three-seed ensemble.',
            'prediction_use': 'Diagnostic only; no replacement of original models, feature selection or test-based model choice.',
            'reproduce': 'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-research/bin/python -m research.notebook_censoring_sensitivity',
        },
        'settings': SETTINGS, 'training_cohorts': summaries,
        'validation': cohort_summary(validation, VALIDATION_CUTOFF),
        'performance': rows, 'differences': differences, 'history': histories,
        'limitations': [
            'Admission-date restriction changes sample size and seasonal composition as well as censoring; this is not an isolated estimate of the effect of IPCW.',
            'The same validation data previously selected the settings; this is an exploratory sensitivity check, not fresh validation or a new model competition.',
            'A single neural seed does not measure initialization uncertainty and is not comparable to the original three-seed ensemble.',
            'The restricted cohort has complete follow-up for the 90-day binary target, but may still be censored before the neural model\'s 180-day horizon.',
            'This diagnostic cannot verify the final-update-time proxy or intake-time feature availability.',
        ],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/private_snapshots/lifecycle-2026-12-20/episodes.csv.gz')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/private_snapshots/lifecycle-2026-12-20/split_manifest.csv.gz')
    parser.add_argument('--audit', type=Path, default=ROOT / 'results/lifecycle_20261220/data_audit.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/notebook_exploration_archive/science_sensitivity.json')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()
