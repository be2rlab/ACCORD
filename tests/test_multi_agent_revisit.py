"""Tests for Phase 5 multi-resolution revisit correction and multi-agent session viewer."""
import json

import numpy as np
import pytest
import yaml

from accord.artifacts import write_manifest
from accord.geometry import tum_line
from accord.mapper import revisit
from accord.multi_agent import fuse_session
from scripts import view_session


def _heterogeneous_submaps():
    # Two submaps with different resolutions ((160, 240) vs (200, 320)) observing the same z = 2.0 m wall.
    configs = [
        ((160, 240), np.array([[120.0, 0.0, 120.0], [0.0, 120.0, 80.0], [0.0, 0.0, 1.0]]), 0.04, 0.0),
        ((200, 320), np.array([[160.0, 0.0, 160.0], [0.0, 160.0, 100.0], [0.0, 0.0, 1.0]]), -0.04, 0.05),
    ]
    submaps, poses = [], []
    for idx, (shape, K, err, shift_x) in enumerate(configs):
        local = np.tile(np.eye(4), (2, 1, 1))
        local[1, 0, 3] = 0.08
        submaps.append({
            'id': f'agent_{idx}/000000',
            'frame_ids': [f'agent_{idx}/0', f'agent_{idx}/1'],
            'depth': np.full((2, *shape), 2.0 * np.exp(err), dtype=np.float32),
            'conf': np.ones((2, *shape), dtype=np.float32),
            'rgb': np.full((2, *shape, 3), 140, dtype=np.uint8),
            'intrinsics': np.tile(K, (2, 1, 1)),
            'poses': local,
        })
        T = np.eye(4)
        T[0, 3] = shift_x
        poses.append(T)
    return submaps, poses


def test_revisit_corrections_and_agreement_support_heterogeneous_resolutions(mapping):
    cfg = dict(mapping, revisit_prior_pairs=1e-6, revisit_min_shared=100)
    submaps, poses = _heterogeneous_submaps()

    applied, info = revisit.corrections(submaps, poses, [1.0, 1.0], cfg)
    c = np.concatenate(applied)
    np.testing.assert_allclose(c, [0.04, 0.04, -0.04, -0.04], atol=2e-3)
    assert info['with_pairs'] == 1.0

    agr = revisit.Agreement(cfg)
    for m, sm in enumerate(submaps):
        agr.place(m, poses[m], 1.0, sm)
    online = agr.corrections()
    np.testing.assert_allclose(np.concatenate([online[0][0], online[1][0]]), c, atol=1e-6)


def test_fuse_session_with_revisit_and_view_session_scene(tmp_path):
    submaps, poses = _heterogeneous_submaps()
    agents_yaml = []
    for idx, (sm, pose) in enumerate(zip(submaps, poses)):
        aid = f'robot_0{idx + 1}'
        rid = f'run_0{idx + 1}'
        run = tmp_path / rid
        (run / 'map' / 'submaps').mkdir(parents=True)
        np.savez_compressed(
            run / 'map' / 'submaps' / '000000.npz',
            depth=sm['depth'],
            conf=sm['conf'],
            rgb=sm['rgb'],
            intrinsics=sm['intrinsics'],
            poses=sm['poses'],
        )
        (run / 'map' / 'map_index.json').write_text(json.dumps({
            'submaps': {
                '000000': {
                    'file': 'submaps/000000.npz',
                    'frame_ids': ['1000000000', '1500000000'],
                    'center': 0,
                    'timestamp': 1.0,
                    'scale': 1.0,
                    'T_odom_submap': np.eye(4).tolist(),
                    'T_map_submap': np.eye(4).tolist(),
                }
            },
            'last_sensor_time': 1.5,
        }), encoding='utf-8')
        (run / 'run.json').write_text(json.dumps({
            'state': 'completed',
            'poses': 2,
            'config': {'mapping': {'voxel_m': 0.02, 'pixel_step': 4, 'revisit_min_shared': 100}},
        }), encoding='utf-8')
        (run / 'events.jsonl').write_text('{"kind":"done"}\n', encoding='utf-8')
        tum_text = tum_line(1.0, np.eye(4)) + tum_line(1.5, sm['poses'][1])
        for name in ('trajectory.tum', 'camera_trajectory.tum', 'map_trajectory.tum', 'map_trajectory_final.tum'):
            (run / name).write_text(tum_text, encoding='utf-8')
        write_manifest(run, aid, rid, 'revisit_sess', 'completed')
        agents_yaml.append({
            'agent_id': aid,
            'run_id': rid,
            'artifact': str(run),
            'coordinate_frame': f'odom_{aid}',
            'time_unit': 'ns',
            'length_unit': 'm',
            'handedness': 'right',
        })

    session_yaml = tmp_path / 'session.yaml'
    session_yaml.write_text(yaml.safe_dump({
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': 'revisit_sess',
        'reference_agent_id': 'robot_01',
        'agents': agents_yaml,
        'initial_placement': {
            'robot_02': {'transform': poses[1].tolist(), 'type': 'se3', 'source': 'user'},
        },
    }), encoding='utf-8')

    out = tmp_path / 'session_out'
    report = fuse_session(session_yaml, out, mode='prior', revisit_correction=True)
    assert report['passed'] is True
    assert report['revisit_stats'] is not None
    assert report['revisit_stats']['with_pairs'] == 1.0

    card = view_session.session_card(out)
    assert 'PASSED' in card and 'revisit_sess' in card and 'robot_01' in card
    scene = view_session.load_session_scene(out)
    assert len(scene['trajectories']) == 2
    assert len(scene['xyz']) > 100

    rr = pytest.importorskip('rerun')
    rrd_path = tmp_path / 'session.rrd'
    assert view_session.main(['--session', str(out), '--save', str(rrd_path)]) == 0
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0
