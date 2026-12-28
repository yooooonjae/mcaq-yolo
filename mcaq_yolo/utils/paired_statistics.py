"""Paired seed comparisons from completed, provenance-matched experiment runs."""
import copy
import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t

from .dataset_index import file_hash

METRICS = ('mAP50', 'mAP50_95', 'AP_small', 'AP_medium', 'AP_large')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def paired_effect(deltas):
    """Mean difference, two-sided paired Student t inference conditional on the dataset."""
    n = len(deltas)
    mean = statistics.mean(deltas) if n else None
    sd = statistics.stdev(deltas) if n > 1 else None
    report = dict(n=n, mean_delta=mean, sd_delta=sd, ci95=None, p_value=None)
    if n < 2 or not sd:
        report['inference_note'] = 'insufficient_pairs' if n < 2 else 'zero_sample_variance'
        return report
    se = sd / math.sqrt(n)
    margin = float(t.ppf(.975, n - 1)) * se
    report.update(ci95=[mean - margin, mean + margin],
                  p_value=float(2 * t.sf(abs(mean / se), n - 1)))
    return report


def bh_adjust(p_values):
    """Benjamini-Hochberg step-up adjustment, omitting unavailable hypotheses."""
    adjusted = [None] * len(p_values)
    order = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    running = 1.
    for rank in range(len(order), 0, -1):
        p, i = order[rank - 1]
        running = min(running, p * len(order) / rank)
        adjusted[i] = running
    return adjusted


def provenance(path, baseline, control):
    """Return run info or reject incomplete provenance and undocumented treatments."""
    from ..experiments import make_variant, LEGACY_NO_ANNEALING

    manifest = json.loads(path.with_name('manifest.json').read_text())
    result = json.loads(path.read_text())
    cfg = copy.deepcopy(manifest['config'])
    variant = cfg.pop('experiment_variant')
    seed = cfg.pop('seed')
    cfg.pop('output_dir', None)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError('seed must be an integer')
    if variant not in (baseline, control):
        return None
    if path.parent.name != f'seed_{seed}' or path.parent.parent.name != variant:
        raise ValueError('run directory does not agree with manifest variant/seed')
    if result.get('schedule_completed') is not True:
        raise ValueError('schedule not completed')

    # Normalize only the well-defined treatment differences in make_variant().
    expected = make_variant(cfg, variant, seed, '')
    for section, keys in {'curriculum': ('enabled', 'sample_enabled', 'precision_enabled', 'schedule_mode'),
                          'quantization': ('allocation_policy', 'smooth_transitions')}.items():
        for key in keys:
            if cfg[section].get(key) != expected[section][key]:
                raise ValueError(f'unexpected treatment setting: {section}.{key}')
            cfg[section].pop(key)
    if LEGACY_NO_ANNEALING in (baseline, control):
        if {baseline, control} != {'legacy', LEGACY_NO_ANNEALING}:
            raise ValueError('no-annealing control is only matched against legacy')
        required_temperature = 1. if variant == LEGACY_NO_ANNEALING else 10.
        if cfg['curriculum'].get('initial_temperature', 10.) != required_temperature:
            raise ValueError('matched legacy/no-annealing control requires initial_temperature=10/1')
        cfg['curriculum'].pop('initial_temperature', None)

    index_path = path.with_name('dataset_index.json')
    index_hash = manifest.get('dataset_index_sha256')
    if not digest(index_hash) or file_hash(index_path) != index_hash:
        raise ValueError('missing or changed dataset index')
    index = json.loads(index_path.read_text())
    required_splits = {'train', 'val', result['evaluation_split'], result['selection_split']}
    for split in required_splits:
        if not index.get(split):
            raise ValueError(f'missing dataset index split: {split}')
    for records in index.values():
        for record in records:
            if not digest(record.get('image_sha256')):
                raise ValueError('missing image content digest')

    hashes = manifest['input_sha256']
    if not all(digest(hashes.get(key)) for key in ('teacher', 'data_yaml')):
        raise ValueError('teacher or dataset YAML digest missing')
    pretrained = cfg['model'].get('pretrained', True)
    if pretrained and not digest(hashes.get('student')):
        raise ValueError('pretrained student digest missing')
    source = manifest['source_sha256']
    if not source or not all(digest(v) for v in source.values()):
        raise ValueError('source digest missing')
    model = copy.deepcopy(manifest['model'])
    if not model.get('architecture'):
        raise ValueError('model architecture missing')
    # Model manifest reflects the same treatment variables checked above.
    for key, setting in (('allocation_policy', expected['quantization']['allocation_policy']),
                         ('gate', expected['quantization']['smooth_transitions'])):
        if model.pop(key, None) != setting:
            raise ValueError(f'model manifest disagrees with treatment: {key}')
    evaluation = result['evaluation']
    # Selection method can differ legitimately across curriculum variants; expose it
    # per seed instead of pooling unlike selection protocols.
    protocol = {k: result[k] for k in ('selection_split', 'selection_policy', 'selection_metric',
                                       'evaluation_split', 'evaluation_scope', 'backend', 'weights')}
    protocol.update(protocol=evaluation['protocol'], protocol_details=evaluation['protocol_details'])
    if not protocol['protocol'] or not protocol['protocol_details']:
        raise ValueError('missing evaluation protocol/details')
    cohort = dict(config=cfg, dataset_index_sha256=index_hash, input_sha256=hashes,
                  source_sha256=source, model=model, protocol=protocol,
                  runtime={k: manifest[k] for k in ('python', 'torch', 'ultralytics', 'cuda')})
    return variant, seed, cohort, result


def compare_runs(root, baseline='both', controls=None, bit_tolerance=.1, metrics=None):
    """Read actual run artifacts, never use an unverified historical summary CSV."""
    from ..experiments import VARIANTS, LEGACY_NO_ANNEALING

    if not finite(bit_tolerance) or bit_tolerance < 0:
        raise ValueError('bit tolerance must be finite and nonnegative')
    metrics = list(METRICS if metrics is None else metrics)
    if not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= set(METRICS):
        raise ValueError('provide at least one distinct known accuracy metric')
    root = Path(root)
    paths = sorted(root.glob('*/seed_*/result.json'))
    available = {p.parent.parent.name for p in paths}
    known = set(VARIANTS) | {LEGACY_NO_ANNEALING}
    if baseline not in known:
        raise ValueError(f'unknown baseline: {baseline}')
    if controls is None:
        controls = sorted((available & known) - {baseline, LEGACY_NO_ANNEALING})
        if baseline == 'legacy' and LEGACY_NO_ANNEALING in available:
            controls.append(LEGACY_NO_ANNEALING)
        elif baseline == LEGACY_NO_ANNEALING:
            controls = ['legacy'] if 'legacy' in available else []
    if not controls or baseline in controls or not set(controls) <= known or len(set(controls)) != len(controls):
        raise ValueError('provide at least one distinct known comparison control')
    report = dict(baseline=baseline, controls=controls, metrics=metrics, bit_tolerance=bit_tolerance,
                  method='paired Student t, two-sided; 95% unadjusted t CI of mean baseline-minus-control seed differences',
                  inference_scope='Independent seed pairs, approximately normal differences; conditional on fixed dataset and protocol. Small n is exploratory.',
                  multiple_testing='Benjamini-Hochberg across all available contrast × accuracy metric p-values in this report; unavailable tests omitted. Dependence between metrics and shared baseline should be considered.',
                  precision_caveat='Precision matched means all metric-contributing pairs within tolerance on achieved element-weighted mean bits; this does not establish identical distributions or packed deployment costs.',
                  cohorts={}, comparisons=[], excluded_runs=[], unmatched_controls=[])
    for control in controls:
        groups = {}
        for path in paths:
            if path.parent.parent.name not in (baseline, control):
                continue
            try:
                info = provenance(path, baseline, control)
                if info is None:
                    raise ValueError('unrecognized manifest variant')
                variant, seed, cohort, result = info
                key = fingerprint(cohort)
            except (ValueError, KeyError, TypeError, OSError) as error:
                report['excluded_runs'].append(dict(control=control, path=str(path.relative_to(root)), reason=str(error)))
                continue
            report['cohorts'][key] = cohort
            group = groups.setdefault(key, {baseline: {}, control: {}})
            if seed in group[variant]:
                raise ValueError(f'duplicate run: {variant}, seed {seed}')
            group[variant][seed] = result
        if not groups:
            report['unmatched_controls'].append(control)
        for key, runs in sorted(groups.items()):
            a, b = runs[baseline], runs[control]
            shared = sorted(a.keys() & b.keys())
            comparison = dict(cohort_sha256=key, control=control, paired_seeds=shared,
                              baseline_only_seeds=sorted(a.keys() - b.keys()),
                              control_only_seeds=sorted(b.keys() - a.keys()),
                              status='matched' if shared else 'no_matching_seeds_or_provenance',
                              metrics={})
            for metric in metrics:
                metric_pairs = []
                missing = []
                for seed in shared:
                    ar, br = a[seed], b[seed]
                    av, bv = ar['evaluation'].get(metric), br['evaluation'].get(metric)
                    if not (finite(av) and finite(bv) and 0 <= av <= 1 and 0 <= bv <= 1):
                        missing.append(seed)
                        continue
                    ab = ar['evaluation'].get('bit_diagnostics', {}).get('element_mean_bits')
                    bb = br['evaluation'].get('bit_diagnostics', {}).get('element_mean_bits')
                    gap = ab - bb if finite(ab) and finite(bb) else None
                    metric_pairs.append(dict(seed=seed, baseline=av, control=bv, delta=av-bv,
                                             baseline_element_bits=ab if finite(ab) else None,
                                             control_element_bits=bb if finite(bb) else None, bit_delta=gap,
                                             baseline_selection_method=ar.get('selection_method'),
                                             control_selection_method=br.get('selection_method'),
                                             baseline_final_policy_trained=ar.get('final_policy_trained'),
                                             control_final_policy_trained=br.get('final_policy_trained')))
                effects = paired_effect([record['delta'] for record in metric_pairs])
                gaps = [record['bit_delta'] for record in metric_pairs]
                if not gaps or any(g is None for g in gaps):
                    precision = 'unknown'
                elif all(abs(g) <= bit_tolerance for g in gaps):
                    precision = 'matched_within_tolerance'
                else:
                    precision = 'not_matched'
                effects.update(pairs=metric_pairs, unavailable_metric_seeds=missing,
                               precision_status=precision,
                               max_abs_bit_delta=max(map(abs, gaps)) if gaps and None not in gaps else None)
                comparison['metrics'][metric] = effects
            report['comparisons'].append(comparison)
    tests = [m for c in report['comparisons'] for m in c['metrics'].values()]
    for test, q in zip(tests, bh_adjust([record['p_value'] for record in tests])):
        test['p_bh'] = q
    report['multiplicity_tests'] = sum(record['p_value'] is not None for record in tests)
    return report
