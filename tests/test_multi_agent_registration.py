"""Tests for Phase 4 automatic VPR candidate retrieval, PCM outlier rejection, and registration."""
import json

import numpy as np
import pytest
import yaml

from accord.artifacts import write_manifest
from accord.geometry import tum_line
from accord.mapper import sim3
from accord.mapper.fusion import read_ply
from accord.multi_agent import fuse_session
from accord.multi_agent.pcm import select_consistent_set
from test_mapper import CELL, DOTS, K, SHAPE


def _render_wall_frame(column, depth_value=2.0, id_offset=0):
    rgb = np.zeros((*SHAPE, 3), dtype=np.uint8)
    u = DOTS[:, 0] - column + 64
    seen = np.flatnonzero((u >= 0) & (u < SHAPE[1]))
    ids = seen + id_offset
    rgb[DOTS[seen, 1], u[seen]] = np.column_stack((ids >> 8, ids & 255, np.full(len(seen), 255)))
    depth = np.full(SHAPE, depth_value, dtype=np.float32)
    conf = np.ones(SHAPE, dtype=np.float32)
    return rgb, depth, conf


def _make_dotted_agent_run(root, agent_id, run_id, columns, T_G_Ai=None, id_offset=0):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'map' / 'submaps').mkdir(parents=True, exist_ok=True)
    s_g = sim3.scale(T_G_Ai) if T_G_Ai is not None else 1.0
    T_inv = sim3.inverse(T_G_Ai) if T_G_Ai is not None else np.eye(4)

    submaps_index = {}
    tum_lines = []
    for idx, col in enumerate(columns):
        sid = f'{idx:06d}'
        T_G_submap = np.eye(4)
        T_G_submap[0, 3] = col * CELL
        T_Ai_submap = sim3.pose(T_inv @ T_G_submap)
        rgb, depth, conf = _render_wall_frame(col, depth_value=2.0 / s_g, id_offset=id_offset)
        np.savez_compressed(
            root / 'map' / 'submaps' / f'{sid}.npz',
            depth=depth[None],
            conf=conf[None],
            rgb=rgb[None],
            intrinsics=K[None],
            poses=np.eye(4)[None],
        )
        t_s = 1.0 + idx * 1.0
        stamp = str(int(round(t_s * 1e9)))
        submaps_index[sid] = {
            'file': f'submaps/{sid}.npz',
            'frame_ids': [stamp],
            'center': 0,
            'timestamp': t_s,
            'scale': 1.0,
            'T_odom_submap': T_Ai_submap.tolist(),
            'T_map_submap': T_Ai_submap.tolist(),
            'alignment_rmse_m': 0.0,
        }
        tum_lines.append(tum_line(t_s, T_Ai_submap))

    (root / 'map' / 'map_index.json').write_text(
        json.dumps({'submaps': submaps_index, 'last_sensor_time': float(len(columns))}),
        encoding='utf-8',
    )
    (root / 'run.json').write_text(json.dumps({
        'state': 'completed',
        'dataset': 'euroc',
        'sequence': 'synthetic_wall',
        'poses': len(columns),
        'config': {'mapping': {'voxel_m': 0.02, 'pixel_step': 2}},
    }), encoding='utf-8')
    (root / 'events.jsonl').write_text('{"kind":"done"}\n', encoding='utf-8')
    tum_text = ''.join(tum_lines)
    for name in ('trajectory.tum', 'camera_trajectory.tum', 'map_trajectory.tum', 'map_trajectory_final.tum'):
        (root / name).write_text(tum_text, encoding='utf-8')
    write_manifest(root, agent_id=agent_id, run_id=run_id, session_id='auto_sess', status='completed')


def _write_session(path, session_id, ref_id, agents):
    payload = {
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': session_id,
        'reference_agent_id': ref_id,
        'agents': [
            {
                'agent_id': aid,
                'run_id': rid,
                'artifact': str(art),
                'coordinate_frame': f'odom_{aid}',
                'time_unit': 'ns',
                'length_unit': 'm',
                'handedness': 'right',
            }
            for aid, rid, art in agents
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
    return path


def test_auto_registration_without_prior_recovers_sim3_pose_and_aligns_map(tmp_path, matcher, mapping):
    run_a = tmp_path / 'run_a'
    run_b = tmp_path / 'run_b'
    T_G_Ab_true = sim3.exp(np.array([3.0, -2.0, 0.5, 0.0, 0.0, np.radians(35.0), np.log(1.15)]))

    _make_dotted_agent_run(run_a, 'robot_01', 'run_01', columns=[10, 18, 26], T_G_Ai=None)
    _make_dotted_agent_run(run_b, 'robot_02', 'run_02', columns=[12, 20, 28], T_G_Ai=T_G_Ab_true)

    session_yaml = _write_session(
        tmp_path / 'session.yaml',
        session_id='auto_reg_01',
        ref_id='robot_01',
        agents=[('robot_01', 'run_01', run_a), ('robot_02', 'run_02', run_b)],
    )
    out = tmp_path / 'session_out'
    report = fuse_session(
        session_yaml,
        out,
        mode='auto',
        voxel_m=0.01,
        pixel_step=2,
        matcher=matcher,
        cfg=dict(mapping, vpr_min_similarity=0.2, vpr_top_k=3),
    )

    assert report['passed'] is True
    assert report['registered_agent_count'] == 2
    assert report['constraints_summary']['accepted'] >= 2
    T_G_Ab_est = np.asarray(report['agents']['robot_02']['T_G_Ai'], float)
    delta = sim3.log(sim3.inverse(T_G_Ab_true) @ T_G_Ab_est)
    assert np.linalg.norm(delta[:3]) < 0.03
    assert np.degrees(np.linalg.norm(delta[3:6])) < 0.5
    assert abs(delta[6]) < 0.005
    np.testing.assert_allclose(T_G_Ab_est, T_G_Ab_true, atol=0.03)

    pts = read_ply(out / 'global_map.ply')
    np.testing.assert_allclose(pts[:, 2], 2.0, atol=0.03)


def test_pcm_rejects_outliers_and_keeps_consistent_clique():
    T_true = sim3.exp(np.array([2.0, -1.0, 0.3, 0.0, 0.0, np.radians(20.0), np.log(1.1)]))
    poses_by_agent = {
        'robot_01': {f'{i:06d}': np.eye(4) for i in range(5)},
        'robot_02': {f'{i:06d}': np.eye(4) for i in range(5)},
    }
    for i in range(5):
        poses_by_agent['robot_01'][f'{i:06d}'][0, 3] = 0.2 * i
        poses_by_agent['robot_02'][f'{i:06d}'] = sim3.pose(sim3.inverse(T_true) @ poses_by_agent['robot_01'][f'{i:06d}'])

    candidates = []
    # Three mutually consistent measurements around T_true.
    for i in range(3):
        Ta_u = poses_by_agent['robot_01'][f'{i:06d}']
        Tb_v = poses_by_agent['robot_02'][f'{i:06d}']
        M_uv = sim3.inverse(Ta_u) @ T_true @ Tb_v
        scale_ratio = 1.0 / sim3.scale(M_uv)
        T_uv = sim3.pose(M_uv)
        candidates.append({
            'agent_a': 'robot_01',
            'submap_a': f'{i:06d}',
            'agent_b': 'robot_02',
            'submap_b': f'{i:06d}',
            'T_a_b': T_uv,
            'scale': scale_ratio,
            'confidence': 0.85,
        })
    # Two conflicting outlier measurements.
    for idx, shift_x in ((3, 4.5), (4, -3.5)):
        bad_T = np.eye(4)
        bad_T[0, 3] = shift_x
        candidates.append({
            'agent_a': 'robot_01',
            'submap_a': f'{idx:06d}',
            'agent_b': 'robot_02',
            'submap_b': f'{idx:06d}',
            'T_a_b': bad_T,
            'scale': 1.0,
            'confidence': 0.95,
        })

    accepted, rejected = select_consistent_set(candidates, poses_by_agent, min_clique_size=2)
    assert accepted == [0, 1, 2]
    assert rejected == {3: 'pcm_inconsistent', 4: 'pcm_inconsistent'}


def test_disjoint_agents_produce_zero_constraints_and_mark_second_unregistered(tmp_path, matcher, mapping):
    run_a = tmp_path / 'run_a'
    run_c = tmp_path / 'run_c'
    _make_dotted_agent_run(run_a, 'robot_01', 'run_01', columns=[10, 18], id_offset=0)
    _make_dotted_agent_run(run_c, 'robot_03', 'run_03', columns=[10, 18], id_offset=5000)

    session_yaml = _write_session(
        tmp_path / 'session.yaml',
        session_id='disjoint_01',
        ref_id='robot_01',
        agents=[('robot_01', 'run_01', run_a), ('robot_03', 'run_03', run_c)],
    )
    out = tmp_path / 'session_out'
    report = fuse_session(session_yaml, out, mode='auto', voxel_m=0.02, pixel_step=2, matcher=matcher, cfg=mapping)

    assert report['passed'] is True
    assert report['registered_agent_count'] == 1
    assert report['unregistered_agent_count'] == 1
    assert report['constraints_summary']['accepted'] == 0
    assert report['agents']['robot_03']['registered'] is False
    assert not (out / 'global_trajectories' / 'robot_03.tum').exists()
