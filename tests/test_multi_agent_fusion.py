"""Tests for Phase 1 multi-agent session validation and offline prior-based fusion."""
import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from accord.artifacts import write_manifest
from accord.geometry import tum_line
from accord.mapper import sim3
from accord.mapper.fusion import read_ply
from accord.multi_agent import fuse_session, load_session
from accord.multi_agent.report import verify_session_output_manifest

K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]])


def _make_agent_run(
    root,
    agent_id,
    run_id,
    wall_z_local=2.0,
    T_world_from_local=None,
    timestamps=(1_000_000_000, 1_500_000_000),
    with_manifest=True,
    shape=(64, 64),
    color=(120, 180, 220),
):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'map' / 'submaps').mkdir(parents=True, exist_ok=True)

    # Synthetic submap where pixels project to points on a plane in global coordinates,
    # expressed inside the agent's local frame (or shifted by inverse of T_world_from_local).
    n = len(timestamps)
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.linspace(-0.1, 0.1, n)
    depth = np.full((n, *shape), wall_z_local, dtype=np.float32)
    conf = np.ones((n, *shape), dtype=np.float32)
    rgb = np.zeros((n, *shape, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = color
    intrinsics = np.tile(K, (n, 1, 1))

    T_Ai_submap = np.eye(4)
    if T_world_from_local is not None:
        # Place the local submap so that T_world_from_local @ T_Ai_submap maps submap origin to world origin.
        s = sim3.scale(T_world_from_local)
        T_Ai_submap = sim3.pose(sim3.inverse(T_world_from_local))
        poses[:, :3, 3] /= s
        depth /= s

    np.savez_compressed(
        root / 'map' / 'submaps' / '000000.npz',
        depth=depth,
        conf=conf,
        rgb=rgb,
        intrinsics=intrinsics,
        poses=poses,
    )
    frame_ids = [str(ts) for ts in timestamps]
    map_index = {
        'submaps': {
            '000000': {
                'file': 'submaps/000000.npz',
                'frame_ids': frame_ids,
                'center': 0,
                'timestamp': timestamps[0] * 1e-9,
                'scale': 1.0,
                'T_odom_submap': T_Ai_submap.tolist(),
                'T_map_submap': T_Ai_submap.tolist(),
                'alignment_rmse_m': 0.0,
            }
        },
        'last_sensor_time': timestamps[-1] * 1e-9,
    }
    (root / 'map' / 'map_index.json').write_text(json.dumps(map_index, indent=2), encoding='utf-8')
    (root / 'run.json').write_text(json.dumps({
        'state': 'completed',
        'dataset': 'euroc',
        'sequence': 'synthetic',
        'poses': n,
        'config': {'mapping': {'voxel_m': 0.02, 'pixel_step': 2}},
    }), encoding='utf-8')
    (root / 'events.jsonl').write_text('{"kind":"done"}\n', encoding='utf-8')
    tum_lines = ''.join(tum_line(ts * 1e-9, T_Ai_submap) for ts in timestamps)
    for name in ('trajectory.tum', 'camera_trajectory.tum', 'map_trajectory.tum', 'map_trajectory_final.tum'):
        (root / name).write_text(tum_lines, encoding='utf-8')

    if with_manifest:
        write_manifest(root, agent_id=agent_id, run_id=run_id, session_id='sess_01', status='completed')


def _write_session_yaml(path, session_id, ref_id, agents, initial_placement=None):
    payload = {
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': session_id,
        'reference_agent_id': ref_id,
        'agents': agents,
    }
    if initial_placement is not None:
        payload['initial_placement'] = initial_placement
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
    return path


def _agent_entry(agent_id, run_id, artifact):
    return {
        'agent_id': agent_id,
        'run_id': run_id,
        'artifact': str(artifact),
        'coordinate_frame': f'odom_{agent_id}',
        'time_unit': 'ns',
        'length_unit': 'm',
        'handedness': 'right',
    }


def test_offline_fusion_with_sim3_prior_preserves_sources_and_namespaces_frames(tmp_path):
    run_a = tmp_path / 'run_a'
    run_b = tmp_path / 'run_b'
    T_G_Ab = sim3.exp(np.array([0.8, -0.4, 0.2, 0.0, 0.0, np.radians(25.0), np.log(1.25)]))

    # Identical timestamps intentionally test that frame_ids do not collide across agents!
    _make_agent_run(run_a, 'robot_01', 'run_01', wall_z_local=2.0, T_world_from_local=None)
    _make_agent_run(run_b, 'robot_02', 'run_02', wall_z_local=2.0, T_world_from_local=T_G_Ab)

    hash_a_before = hashlib.sha256((run_a / 'map' / 'map_index.json').read_bytes()).hexdigest()
    hash_b_before = hashlib.sha256((run_b / 'map' / 'map_index.json').read_bytes()).hexdigest()

    session_yaml = _write_session_yaml(
        tmp_path / 'session.yaml',
        session_id='warehouse_01',
        ref_id='robot_01',
        agents=[
            _agent_entry('robot_01', 'run_01', run_a),
            _agent_entry('robot_02', 'run_02', run_b),
        ],
        initial_placement={
            'robot_02': {
                'transform': T_G_Ab.tolist(),
                'type': 'sim3',
                'source': 'user',
            }
        },
    )

    out = tmp_path / 'session_out'
    report = fuse_session(session_yaml, out, mode='prior', voxel_m=0.01, pixel_step=2)

    assert report['passed'] is True
    assert report['registered_agent_count'] == 2
    assert report['unregistered_agent_count'] == 0
    assert report['per_agent_points']['robot_01'] > 1000
    assert report['per_agent_points']['robot_02'] > 1000

    # Both robots saw the z = 2.0 wall in global frame G.
    pts = read_ply(out / 'global_map.ply')
    assert len(pts) > 500
    np.testing.assert_allclose(pts[:, 2], 2.0, atol=0.02)

    # Global trajectory of robot_02 maps back to identity in G.
    traj_b = np.loadtxt(out / 'global_trajectories' / 'robot_02.tum')
    np.testing.assert_allclose(traj_b[:, 1:4], 0.0, atol=1e-6)
    np.testing.assert_allclose(traj_b[:, 4:8], np.tile([0.0, 0.0, 0.0, 1.0], (len(traj_b), 1)), atol=1e-6)

    # Output manifest validates and source runs were never mutated.
    out_manifest = verify_session_output_manifest(out / 'manifest.json')
    assert out_manifest['session_id'] == 'warehouse_01'
    assert hashlib.sha256((run_a / 'map' / 'map_index.json').read_bytes()).hexdigest() == hash_a_before
    assert hashlib.sha256((run_b / 'map' / 'map_index.json').read_bytes()).hexdigest() == hash_b_before


def test_unregistered_agent_without_prior_is_excluded_from_global_map(tmp_path):
    run_a = tmp_path / 'run_a'
    run_c = tmp_path / 'run_c'
    _make_agent_run(run_a, 'robot_01', 'run_01', wall_z_local=2.0)
    _make_agent_run(run_c, 'robot_03', 'run_03', wall_z_local=9.0)

    session_yaml = _write_session_yaml(
        tmp_path / 'session.yaml',
        session_id='warehouse_02',
        ref_id='robot_01',
        agents=[
            _agent_entry('robot_01', 'run_01', run_a),
            _agent_entry('robot_03', 'run_03', run_c),
        ],
    )
    out = tmp_path / 'session_out'
    report = fuse_session(session_yaml, out, mode='prior', voxel_m=0.02, pixel_step=2)

    assert report['passed'] is True
    assert report['registered_agent_count'] == 1
    assert report['unregistered_agent_count'] == 1
    assert report['agents']['robot_03']['registered'] is False
    assert report['agents']['robot_03']['reason'] == 'no_prior_or_inter_agent_constraint'
    assert not (out / 'global_trajectories' / 'robot_03.tum').exists()
    pts = read_ply(out / 'global_map.ply')
    np.testing.assert_allclose(pts[:, 2], 2.0, atol=0.02)


def test_tampered_source_and_legacy_modes(tmp_path):
    run_a = tmp_path / 'run_a'
    run_legacy = tmp_path / 'run_legacy'
    _make_agent_run(run_a, 'robot_01', 'run_01', with_manifest=True)
    _make_agent_run(run_legacy, 'robot_02', 'run_02', with_manifest=False)

    # Legacy run works when allow_legacy=True and fails when allow_legacy=False.
    session_yaml = _write_session_yaml(
        tmp_path / 'session.yaml',
        session_id='legacy_test',
        ref_id='robot_01',
        agents=[
            _agent_entry('robot_01', 'run_01', run_a),
            _agent_entry('robot_02', 'run_02', run_legacy),
        ],
    )
    spec = load_session(session_yaml, allow_legacy=True)
    assert spec.agents[1].legacy is True
    with pytest.raises(FileNotFoundError, match='legacy runs are disallowed'):
        load_session(session_yaml, allow_legacy=False)

    # Tamper with run_a trajectory after manifest creation -> checksum mismatch.
    (run_a / 'trajectory.tum').write_text('corrupted\n', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_session(session_yaml, allow_legacy=True)


def test_session_rejects_duplicate_ids_and_missing_reference_agent(tmp_path):
    run_a = tmp_path / 'run_a'
    run_b = tmp_path / 'run_b'
    _make_agent_run(run_a, 'robot_01', 'run_01')
    _make_agent_run(run_b, 'robot_01', 'run_02')

    dup_yaml = _write_session_yaml(
        tmp_path / 'dup.yaml',
        session_id='dup_test',
        ref_id='robot_01',
        agents=[
            _agent_entry('robot_01', 'run_01', run_a),
            _agent_entry('robot_01', 'run_02', run_b),
        ],
    )
    with pytest.raises(ValueError, match='duplicate agent_id'):
        load_session(dup_yaml)

    bad_ref_yaml = _write_session_yaml(
        tmp_path / 'bad_ref.yaml',
        session_id='ref_test',
        ref_id='missing_robot',
        agents=[_agent_entry('robot_01', 'run_01', run_a)],
    )
    with pytest.raises(ValueError, match='reference_agent_id'):
        load_session(bad_ref_yaml)
