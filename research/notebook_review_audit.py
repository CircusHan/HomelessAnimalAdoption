"""Post-hoc aggregate audit of the frozen notebook90 experiment.

Does not train, tune, select features, or modify any original model artifact.
The additional comparisons are conditional diagnostics, not fresh validation.
Individual records, agency identities, predictions and labels stay private.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from research.competing import CensoringKM, horizon_target, observed

ROOT = Path(__file__).resolve().parents[1]
TEST_SPLITS = ('test_seen', 'test_heldout')
MODEL_NAMES = ('AJ', 'logistic', 'hist_boost', 'nn_tabular_raw')
USES = {
    'train': '후보 전처리·모델 학습',
    'validation': '설정 선택; 이후 train과 합쳐 최종 재학습',
    'calibration': '원래 분할에 예약; 이번 보정 전 비교에는 미사용',
    'test_seen': '주 성능표: 최종 학습에 있었던 기관',
    'test_heldout': '주 성능표: 해시로 지정해 학습에서 제외한 기관',
    'test_unseen_other': '주 성능표 미포함: 해시 제외군 밖의 신규 기관',
    'test_calibration_only': '주 성능표 미포함: 최종 학습에는 없고 보정 분할에만 있던 기관',
    'unused': '기관 격리를 위한 과거 보류 자료 및 2025년 상반기 공백',
    'excluded': '시간 대리값 품질 규칙에 따라 제외; 원본은 보존',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def horizon_diagnostic(t, event, horizon=90):
    """Exhaustive, disjoint outcome accounting with the experiment's tie rule."""
    t, event = np.asarray(t, float), np.asarray(event, int)
    if not len(t) or t.shape != event.shape or not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError('Expected aligned, nonempty positive durations')
    if not np.isin(event, range(7)).all():
        raise ValueError('Unknown event code')
    km = CensoringKM().fit(t, event)
    y, w = horizon_target(t, event, horizon, km)
    adoption = (event == 1) & (t <= horizon)
    competing = (event > 1) & (t <= horizon)
    censored = (event == 0) & (t < horizon)
    no_event = ~(adoption | competing | censored)
    assert np.all(adoption.astype(int) + competing + censored + no_event == 1)
    return dict(n=len(t), horizon=horizon, adoption_by_90=int(adoption.sum()),
                competing_by_90=int(competing.sum()), no_event_by_90=int(no_event.sum()),
                censored_before_90=int(censored.sum()), known_90=int((w > 0).sum()),
                g90_before=float(km.at(horizon, before=True)),
                min_positive_weight=float(w[w > 0].min()), max_weight=float(w.max()),
                weight_sum=float(w.sum()), effective_n=float(w.sum() ** 2 / np.square(w).sum()),
                weights_all_one=bool(np.allclose(w, 1)),
                weighted_positive_fraction=float(np.average(y, weights=w)))


def coverage_summary(counts):
    """Make the population omitted from the main comparison explicit."""
    primary = sum(counts.get(k, 0) for k in TEST_SPLITS)
    omitted = sum(counts.get(k, 0) for k in ('test_unseen_other', 'test_calibration_only'))
    total = primary + omitted
    return dict(primary_test_n=primary, eligible_test_window_n=total,
                omitted_test_n=omitted, coverage=primary / total if total else None)


def paired_cluster_comparison(care_ids, y, w, predictions, model, reference,
                              repeats=2000, seed=20261220):
    """Resample whole agencies, retaining paired row losses and fixed models.

    This is a row-weighted risk contrast, not an equal-agency average. Neither
    fitted models nor nuisance censoring estimates are refitted in resamples.
    """
    y, w = np.asarray(y), np.asarray(w)
    a, b = np.asarray(predictions[model]), np.asarray(predictions[reference])
    if len(y) == 0 or any(v.shape != y.shape for v in (w, a, b)):
        raise ValueError('Unaligned loss inputs')
    if repeats < 2 or len(care_ids) != len(y):
        raise ValueError('Invalid bootstrap settings')
    delta = w * ((y - a) ** 2 - (y - b) ** 2)
    names, inverse = np.unique(np.asarray(care_ids).astype(str), return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=delta)
    draws = np.random.default_rng(seed).integers(len(names), size=(repeats, len(names)))
    samples = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(model=model, reference=reference, delta=float(delta.mean()),
                lo=float(np.quantile(samples, .025)), hi=float(np.quantile(samples, .975)),
                clusters=len(names), repeats=repeats, seed=seed,
                largest_cluster_fraction=float(counts.max() / counts.sum()),
                posthoc=True, estimand='row-weighted mean Brier(model) - Brier(reference)',
                uncertainty='95% percentile agency bootstrap; fixed fits and weights; no multiplicity adjustment')


def _reload_predictions(run_dir, frame):
    """Verify NPZ row order against freshly restored checkpoint predictions."""
    import joblib
    import torch
    from research.cpu_survival import TabularFeatures, PiecewiseRiskNet, predict_rates, rates_to_probabilities
    torch.set_num_threads(2)
    features = TabularFeatures.from_state(json.loads((run_dir / 'features.json').read_text()))
    x = features.transform(frame)
    baseline = joblib.load(run_dir / 'models/baselines.joblib')
    members = []
    for seed in range(3):
        state = torch.load(run_dir / f'models/tabular_seed{seed}.pt', map_location='cpu', weights_only=True)
        model = PiecewiseRiskNet(**state['config'])
        model.load_state_dict(state['state_dict'])
        members.append(rates_to_probabilities(predict_rates(model, x), [90])[:, 0, 1])
    return dict(AJ=np.full(len(x), baseline['AJ']),
                logistic=baseline['logistic'].predict_proba(x)[:, 1],
                hist_boost=baseline['hist_boost'].predict_proba(x)[:, 1],
                nn_tabular_raw=np.mean(members, axis=0))


def build_audit(data_path, manifest_path, audit_path, models_path, *, root=ROOT):
    data_path, manifest_path, audit_path, models_path = map(Path, (data_path, manifest_path, audit_path, models_path))
    audit = json.loads(audit_path.read_text())
    models = json.loads(models_path.read_text())
    run_dir = root / models['meta']['run_path']
    observed_hashes = {str(p.relative_to(root)): sha256(p) for p in
                       (data_path, manifest_path, audit_path, models_path)}
    if sha256(data_path) != audit['files']['episodes.csv.gz']['sha256'] or sha256(data_path) != models['meta']['data_sha256']:
        raise ValueError('Master provenance mismatch')
    if sha256(manifest_path) != audit['files']['split_manifest.csv.gz']['sha256'] or sha256(manifest_path) != models['meta']['manifest_sha256']:
        raise ValueError('Split provenance mismatch')
    if json.loads((run_dir / 'science_models.json').read_text()) != models:
        raise ValueError('Published model results differ from original run')
    for source, expected in models['run']['source_sha256'].items():
        if sha256(run_dir / 'source' / source) != expected:
            raise ValueError('Archived training source mismatch')
    # A live feature implementation is used only after checking the recorded source.
    if sha256(root / 'research/cpu_survival.py') != models['run']['source_sha256']['research/cpu_survival.py']:
        raise ValueError('Feature/inference implementation changed since frozen run')
    if sha256(root / 'research/competing.py') != models['run']['source_sha256']['research/competing.py']:
        raise ValueError('Outcome/weight implementation changed since frozen run')
    for artifact in ['features.json', 'models/baselines.joblib', 'models/tabular_seed0.pt',
                     'models/tabular_seed1.pt', 'models/tabular_seed2.pt',
                     'test_seen_predictions.npz', 'test_heldout_predictions.npz']:
        path = run_dir / artifact
        observed_hashes[str(path.relative_to(root))] = sha256(path)
    d = pd.read_csv(data_path, dtype={'animal_id': 'string', 'care_id': 'string'},
                    parse_dates=['intake_time', 'end_time'], low_memory=False)
    manifest = pd.read_csv(manifest_path, dtype={'animal_id': 'string', 'care_id': 'string'})
    if d.animal_id.isna().any() or manifest.animal_id.isna().any() or d.animal_id.duplicated().any() or manifest.animal_id.duplicated().any():
        raise ValueError('Invalid episode identity')
    if set(d.animal_id) != set(manifest.animal_id):
        raise ValueError('Manifest population mismatch')
    aligned = manifest.set_index('animal_id').loc[d.animal_id]
    if not np.array_equal(d.care_id, aligned.care_id):
        raise ValueError('Manifest agency mismatch')
    if not np.array_equal(d.primary_eligible, aligned.primary_eligible):
        raise ValueError('Manifest eligibility mismatch')
    d['split'] = aligned.split.to_numpy()
    d['heldout_assignment'] = aligned.heldout_agency_assignment.to_numpy()
    counts = {str(k): int(v) for k, v in d.split.value_counts().items()}
    if counts != audit['split']['counts'] or counts != models['meta']['split_counts']:
        raise ValueError('Split counts differ from frozen run')
    if len(d) != models['meta']['source_rows'] or sum(counts.values()) != len(d):
        raise ValueError('Population accounting mismatch')
    accounting = []
    for split in USES:
        part = d[d.split.eq(split)]
        accounting.append(dict(split=split, n=len(part), agencies=int(part.care_id.nunique()),
                               intake_start=str(part.intake_time.min().date()) if len(part) else None,
                               intake_end=str(part.intake_time.max().date()) if len(part) else None,
                               use=USES[split]))
    unused = d[d.split.eq('unused')]
    gap = unused.intake_time.ge('2025-01-01') & unused.intake_time.lt('2025-07-01')
    unused_breakdown = [dict(reason='2025년 상반기: 원래 분할에서 평가 전 공백으로 보류', n=int(gap.sum())),
                        dict(reason='2023–2024년 해시 지정 제외 기관: 기관 격리를 위해 보류',
                             n=int((~gap & unused.heldout_assignment).sum()))]
    if sum(row['n'] for row in unused_breakdown) != counts['unused']:
        raise ValueError('Unexplained unused records')
    cutoff_map = dict(models['meta']['cutoffs'])
    cutoff_map.update(test_unseen_other=cutoff_map['test_seen'], test_calibration_only=cutoff_map['test_seen'])
    cohorts = {k: d[d.split.eq(k)].reset_index(drop=True) for k in cutoff_map if k != 'final_fit'}
    cohorts['final_fit'] = pd.concat([cohorts['train'], cohorts['validation']], ignore_index=True)
    diagnostics, targets = [], {}
    for name, part in cohorts.items():
        t, event = observed(part, cutoff_map[name])
        diagnostics.append(dict(cohort=name, cutoff=cutoff_map[name], **horizon_diagnostic(t, event)))
        targets[name] = horizon_target(t, event, 90, CensoringKM().fit(t, event))
    comparisons, verification = [], []
    metrics = {(r['split'], r['model']): r for r in models['performance']}
    for split in TEST_SPLITS:
        part = cohorts[split]
        y, w = targets[split]
        restored = _reload_predictions(run_dir, part)
        with np.load(run_dir / f'{split}_predictions.npz', allow_pickle=False) as packed:
            predictions = {name: packed[name] for name in MODEL_NAMES}
        for name, pred in predictions.items():
            if (pred.shape != y.shape or not np.isfinite(pred).all()
                    or np.any(pred < 0) or np.any(pred > 1)):
                raise ValueError('Invalid saved prediction shape/value')
            error = float(np.max(np.abs(restored[name] - pred)))
            loss_error = abs(float(np.mean(w * (y - pred) ** 2)) - metrics[split, name]['brier'])
            if error > 1e-7 or loss_error > 1e-9:
                raise ValueError('Saved predictions do not match restored models/published scores')
            verification.append(dict(split=split, model=name, checked_rows=len(part),
                                     max_prediction_difference=error, brier_difference=loss_error, passed=True))
        for model, reference in [('nn_tabular_raw', 'hist_boost'), ('hist_boost', 'logistic')]:
            comparisons.append(dict(split=split, **paired_cluster_comparison(part.care_id, y, w, predictions, model, reference)))
    days = pd.to_datetime(d.raw_update_time).dt.normalize().value_counts()
    sensitivity = [dict(factor=factor, threshold=float(days.median() * factor),
                        flagged_days=int((days > days.median() * factor).sum()),
                        flagged_rows=int(days[days > days.median() * factor].sum()))
                   for factor in [3, 4, 5, 6, 10]]
    for path, expected in observed_hashes.items():
        if sha256(root / path) != expected:
            raise ValueError('A frozen input/artifact changed during review')
    return dict(schema_version='science-review-v1',
                meta=dict(generated_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                          data_sha256=sha256(data_path), manifest_sha256=sha256(manifest_path),
                          models_sha256=sha256(models_path), source_rows=len(d), posthoc=True,
                          experiment=models['meta']['experiment'], horizon=90),
                provenance=dict(audit_source_sha256=sha256(Path(__file__)),
                    checks=[dict(check=label, passed=True) for label in [
                    'Master/manifest hashes match frozen model run and data audit',
                    'Published model JSON matches original run artifact',
                    'Archived training source matches recorded hashes',
                    'Full split accounting and row/agency/eligibility alignment',
                    'All test predictions independently restored and scores matched',
                    'All saved probabilities finite and within [0, 1]',
                    'Original data/model artifacts unchanged during review']],
                    artifact_sha256=observed_hashes, checkpoint_verification=verification),
                split_accounting=accounting, evaluation_coverage=coverage_summary(counts),
                unused_breakdown=unused_breakdown, horizon_diagnostics=diagnostics,
                cleaning_sensitivity=sensitivity,
                cleaning_scope='Full frozen snapshot, before temporal/agency splits; retrospective outcome-time quality filter, not training-fitted preprocessing or intake-time rule',
                availability=dict(rows=len(d), physical_event_date_verified=int(d.physical_event_date_verified.sum()),
                                  intake_feature_version_verified=int(d.intake_feature_version_verified.sum()),
                                  same_day_proxy=int(d.same_day_proxy.sum())),
                pairwise_comparisons=comparisons,
                limitations=[
                    '추가 감사와 모델 간 구간은 기존 결과를 본 뒤 계산한 탐색적 사후 진단입니다. 새 시험 자료가 아닙니다.',
                    '군집 bootstrap은 기존 적합 모델·검열 가중치를 고정합니다. 재학습·날짜 측정오류·시험 재사용 불확실성은 포함하지 않습니다.',
                    '주 성능표의 기관 두 집합은 같은 자료가 아닙니다. 점수 차이를 기관 이동만의 인과적 영향으로 해석할 수 없습니다.',
                    '문턱값 민감도 표는 제외 건수만 비교합니다. 해당 규칙별 모델 재학습 성능이 검증됐다는 뜻은 아닙니다.',
                    '0건의 시점 검증은 확인된 최초 사건일·입소 입력 버전이 없다는 뜻입니다. 모든 피처에 실제 누수가 발생했다는 증명은 아닙니다.',
                    '불변 해시와 체크포인트 재현은 계산·출처 일관성을 확인합니다. 타깃의 현실 타당성을 증명하지 않습니다.',
                ],
                reproduce='python -m research.notebook_review_audit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/private_snapshots/lifecycle-2026-12-20/episodes.csv.gz')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/private_snapshots/lifecycle-2026-12-20/split_manifest.csv.gz')
    parser.add_argument('--audit', type=Path, default=ROOT / 'results/lifecycle_20261220/data_audit.json')
    parser.add_argument('--models', type=Path, default=ROOT / 'results/notebook_exploration_archive/science_models.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/notebook_exploration_archive/science_review.json')
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        report = build_audit(args.data, args.manifest, args.audit, args.models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), coverage=report['evaluation_coverage'],
                          comparisons=report['pairwise_comparisons']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
