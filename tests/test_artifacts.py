import hashlib
import json

import pytest

from accord.artifacts import build_manifest, read_manifest, validate_manifest, write_manifest


def make_run(root, with_map=True):
    root.mkdir()
    for name in ('events.jsonl', 'trajectory.tum', 'camera_trajectory.tum', 'map_trajectory.tum'):
        (root / name).write_text('0\n', encoding='utf-8')
    (root / 'run.json').write_text(json.dumps({
        'state': 'completed',
        'dataset': 'euroc',
        'sequence': 'V1_01_easy',
        'poses': 42,
        'loops_closed': 1,
        'vision_failed': False,
        'config': {'model': 'thirdparty/da3_weights/base', 'seed': 0},
    }), encoding='utf-8')
    if with_map:
        (root / 'map').mkdir()
        (root / 'map' / 'map_index.json').write_text(json.dumps({'submaps': {}}), encoding='utf-8')
        (root / 'map' / 'graph.json').write_text(json.dumps({'schema': 'accord.local_graph', 'schema_version': 1}),
                                                 encoding='utf-8')
        (root / 'map' / 'submaps').mkdir()
        (root / 'map' / 'submaps' / '000000.npz').write_bytes(b'npz')
        (root / 'descriptors').mkdir()
        (root / 'descriptors' / 'index.json').write_text(json.dumps({'count': 1}), encoding='utf-8')
        (root / 'descriptors' / '000000.npz').write_bytes(b'desc')


def test_manifest_contains_identity_and_checksums(tmp_path):
    run = tmp_path / 'run'
    make_run(run)

    value = write_manifest(run, 'robot_01', 'run_01', 'session_01', 'completed')
    assert value['schema'] == 'accord.multi_agent'
    assert value['schema_version'] == 1
    assert value['agent_id'] == 'robot_01'
    assert value['run_id'] == 'run_01'
    assert value['dataset'] == 'euroc'
    assert value['sequence'] == 'V1_01_easy'
    assert value['model'] == 'thirdparty/da3_weights/base'
    assert len(value['config_sha256']) == 64
    assert value['quality_counters']['poses'] == 42
    assert value['quality_counters']['loops_closed'] == 1
    assert all(not entry['path'].startswith('/') for entry in value['files'])
    paths = {entry['path'] for entry in value['files']}
    assert 'map/graph.json' in paths
    assert 'descriptors/index.json' in paths
    assert 'descriptors/000000.npz' in paths
    assert read_manifest(run / 'manifest.json', require_completed_files=True)['files'] == value['files']


def test_manifest_requires_completed_files_when_requested(tmp_path):
    run = tmp_path / 'run'
    make_run(run, with_map=False)
    write_manifest(run, 'robot_01', 'run_01', status='completed')
    with pytest.raises(ValueError, match='map/map_index.json'):
        read_manifest(run / 'manifest.json', require_completed_files=True)


def test_manifest_detects_changed_artifact(tmp_path):
    run = tmp_path / 'run'
    make_run(run, with_map=False)
    write_manifest(run, 'robot_01', 'run_01')
    (run / 'trajectory.tum').write_text('changed\n', encoding='utf-8')

    with pytest.raises(ValueError, match='checksum mismatch'):
        read_manifest(run / 'manifest.json')


def test_manifest_rejects_traversal_and_bad_schema(tmp_path):
    run = tmp_path / 'run'
    make_run(run, with_map=False)
    value = build_manifest(run, 'robot_01', 'run_01')
    value['files'][0]['path'] = '../outside'
    with pytest.raises(ValueError, match='invalid or duplicate'):
        validate_manifest(value, run)

    value = build_manifest(run, 'robot_01', 'run_01')
    value['schema'] = 'other'
    with pytest.raises(ValueError, match='unsupported manifest schema'):
        validate_manifest(value, run)


def test_manifest_is_atomic_and_does_not_hash_itself(tmp_path):
    run = tmp_path / 'run'
    make_run(run)
    write_manifest(run, 'robot_01', 'run_01')
    manifest = json.loads((run / 'manifest.json').read_text())
    paths = {entry['path'] for entry in manifest['files']}
    assert 'manifest.json' not in paths
    assert not (run / 'manifest.tmp.json').exists()

    entry = next(item for item in manifest['files'] if item['path'] == 'run.json')
    assert entry['sha256'] == hashlib.sha256((run / 'run.json').read_bytes()).hexdigest()
