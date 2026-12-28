import json
from pathlib import Path

import pytest
from scipy.stats import ttest_1samp

from mcaq_yolo.experiments import main, make_variant
from mcaq_yolo.utils.dataset_index import file_hash
from mcaq_yolo.utils.paired_statistics import bh_adjust, compare_runs, paired_effect

HASH = 'f' * 64


def fixture_run(root, variant, seed, ap, *, bits=4., protocol='reference_voc',
                dataset='d', learning_rate=.01, complete=True, corrupt=False):
    run = root / variant / f'seed_{seed}'
    run.mkdir(parents=True)
    config = make_variant(dict(model={'name': 'student.yaml', 'pretrained': False},
                               learning_rate=learning_rate), variant, seed, run)
    index = {split: [{'image_sha256': HASH, 'image': f'{dataset}-{split}',
                      'label_sha256': HASH, 'label': f'{dataset}-{split}.txt'}]
             for split in ('train', 'val', 'test')}
    index_path = run / 'dataset_index.json'
    index_path.write_text(json.dumps(index, indent=2))
    manifest = dict(config=config, input_sha256={'data_yaml': HASH, 'teacher': HASH, 'student': None},
                    dataset_index_sha256=HASH if corrupt else file_hash(index_path),
                    source_sha256={'train.py': HASH}, python='3.11', torch='2.0',
                    ultralytics='8.0', cuda=None, model=dict(
                        architecture={'nc': 1}, allocation_policy=config['quantization']['allocation_policy'],
                        gate=config['quantization']['smooth_transitions']))
    result = dict(schedule_completed=complete, final_policy_trained=True,
                  selection_split='val', selection_policy='integer_endpoint',
                  selection_metric='mAP50', selection_method='validation_mAP50',
                  evaluation_split='test', evaluation_scope='held_out_test',
                  backend='floating_point_qdq', weights='floating_point',
                  evaluation=dict(mAP50=ap, mAP50_95=None, protocol=protocol,
                                  protocol_details={'protocol': protocol},
                                  bit_diagnostics={'element_mean_bits': bits}))
    (run / 'manifest.json').write_text(json.dumps(manifest))
    (run / 'result.json').write_text(json.dumps(result))


def test_student_t_ci_p_and_bh():
    values = [.05, .08, -.01, .03, .09]
    expected = ttest_1samp(values, 0.)
    effect = paired_effect(values)
    assert effect['ci95'] == pytest.approx(list(expected.confidence_interval()))
    assert effect['p_value'] == pytest.approx(expected.pvalue)
    adjusted = bh_adjust([.04, None, .01, .03])
    assert adjusted[1] is None
    assert [adjusted[i] for i in (0, 2, 3)] == pytest.approx([.04, .03, .04])
    assert paired_effect([.1])['p_value'] is None
    assert paired_effect([0., 0., 0.])['ci95'] is None


def test_cli_pairs_seed_intersection_and_exposes_precision_gap(tmp_path):
    for seed, a, b in [(33, .8, .6), (10, .7, .65), (21, .6, .62)]:
        fixture_run(tmp_path, 'both', seed, a, bits=4.3)
        fixture_run(tmp_path, 'uniform', seed, b)
    fixture_run(tmp_path, 'both', 99, .5)
    fixture_run(tmp_path, 'uniform', 98, .5)
    main(['--output-dir', str(tmp_path), '--paired-stats'])
    report = json.loads((tmp_path / 'paired_statistics.json').read_text())
    assert report['multiplicity_tests'] == 1
    comparison, = report['comparisons']
    assert comparison['paired_seeds'] == [10, 21, 33]
    assert comparison['baseline_only_seeds'] == [99]
    assert comparison['control_only_seeds'] == [98]
    metric = comparison['metrics']['mAP50']
    assert metric['mean_delta'] == pytest.approx((.05-.02+.2)/3)
    assert metric['precision_status'] == 'not_matched'
    assert metric['p_bh'] == metric['p_value']
    assert comparison['metrics']['mAP50_95']['unavailable_metric_seeds'] == [10, 21, 33]


@pytest.mark.parametrize('mismatch', ['protocol', 'dataset', 'learning_rate'])
def test_no_pooling_unmatched_provenance(tmp_path, mismatch):
    fixture_run(tmp_path, 'both', 0, .8)
    fixture_run(tmp_path, 'uniform', 0, .6, **{mismatch: .2 if mismatch == 'learning_rate' else 'different'})
    report = compare_runs(tmp_path)
    assert len(report['comparisons']) == 2
    assert all(not c['paired_seeds'] for c in report['comparisons'])
    assert report['multiplicity_tests'] == 0


def test_incomplete_and_corrupt_excluded(tmp_path):
    fixture_run(tmp_path, 'both', 0, .8, corrupt=True)
    fixture_run(tmp_path, 'uniform', 0, .7, complete=False)
    report = compare_runs(tmp_path)
    assert len(report['excluded_runs']) == 2
    assert report['comparisons'] == []


def test_cli_prespecified_metric_family(tmp_path):
    for seed, a, b in [(0, .7, .6), (1, .8, .65), (2, .8, .75)]:
        fixture_run(tmp_path, 'both', seed, a)
        fixture_run(tmp_path, 'uniform', seed, b)
    main(['--output-dir', str(tmp_path), '--paired-stats', '--metrics', 'mAP50'])
    report = json.loads((tmp_path / 'paired_statistics.json').read_text())
    assert report['metrics'] == ['mAP50']
    comparison, = report['comparisons']
    assert set(comparison['metrics']) == {'mAP50'}
    assert report['multiplicity_tests'] == 1
    with pytest.raises(ValueError, match='distinct known accuracy metric'):
        compare_runs(tmp_path, metrics=['mAP50', 'mAP50'])
