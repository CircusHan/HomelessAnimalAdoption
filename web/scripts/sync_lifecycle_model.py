"""Copy a completed lifecycle run and its reliability evidence into the web bundle."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]


def atomic_copy(source, destination):
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_bytes(source.read_bytes())
    temporary.replace(destination)


def validate_public_reference(reference, model_path, model):
    provenance = reference.get('provenance', {})
    if provenance.get('fully_synthetic_inputs') is not True or provenance.get('source_records_used') != 0:
        raise ValueError('Public parity reference must use fully synthetic inputs and zero source records')
    if provenance.get('model_sha256') != hashlib.sha256(model_path.read_bytes()).hexdigest():
        raise ValueError('Regenerate the fully synthetic reference for this exact model before syncing')
    if provenance.get('model_version') != model['model_version']:
        raise ValueError('Reference and model versions disagree')


def sync(source, reference_path=None):
    source = Path(source)
    model = json.loads((source/'web_model.json').read_text())
    summary = json.loads((source/'summary.json').read_text())
    if model.get('kind') != 'piecewise_risk_net_v1' or not model.get('research_only'):
        raise ValueError('Expected a research-only competing-risk model')
    if not model['model_version'].startswith(summary['version']):
        raise ValueError('Model and summary refer to different experiments')
    # Never publish research/web_reference.json: its rows may derive from records.
    reference_path = Path(reference_path) if reference_path else WEB/'tests/piecewise-reference.json'
    reference = json.loads(reference_path.read_text())
    validate_public_reference(reference, source/'web_model.json', model)
    calibration_path = source/'calibration_bins.csv'
    bins = []
    with calibration_path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['model'] != 'nn_tabular_raw' or int(row['horizon']) != 90:
                continue
            bins.append(dict(split=row['split'], model=row['model'], horizon=90,
                             bin=int(row['bin']), n=int(row['n']),
                             predicted=float(row['predicted']), observed=float(row['observed'])))
    summary['calibration_bins'] = bins
    summary['calibration_source_sha256'] = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    if reference_path.resolve() != (WEB/'tests/piecewise-reference.json').resolve():
        atomic_copy(reference_path, WEB/'tests/piecewise-reference.json')
    atomic_copy(source/'web_model.json', WEB/'data/model.json')
    target = WEB/'data/lifecycle_summary.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(target)
    return dict(model_version=model['model_version'], calibration_bins=len(bins))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/lifecycle_20261220/no_image')
    parser.add_argument('--reference', help='Fully synthetic reference generated for this exact model; defaults to the public fixture')
    args = parser.parse_args()
    print(json.dumps(sync(args.source, args.reference)))
