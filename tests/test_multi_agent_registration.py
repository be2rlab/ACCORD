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


def test_loop_cycle_pcm_accepts_drifted_lever_arm_and_runs_fast_on_dense_graph():
    import time
    from accord.multi_agent.pcm import are_consistent, implied_agent_transform

    T_true = sim3.exp(np.array([4.0, -3.0, 0.2, 0.0, 0.0, np.radians(25.0), 0.0]))
    n_inliers = 120
    poses_by_agent = {'robot_01': {}, 'robot_02': {}}
    paths_by_agent = {'robot_01': {}, 'robot_02': {}}
    candidates = []

    for i in range(n_inliers):
        sid = f'{i:06d}'
        x = 0.5 * i  # Up to 59.5 m from origin so small angular drift creates >2 m lever-arm error at t=0.
        T_a = np.eye(4)
        T_a[0, 3] = x
        T_offset = np.eye(4)
        T_offset[1, 3] = 0.5
        # True relative observation between submap a_i and b_i; agent B odometry drifts in yaw at ~0.04 deg/m.
        yaw_drift = np.radians(0.04 * x)
        R_drift = sim3.exp(np.array([0.0, 0.0, 0.0, 0.0, 0.0, yaw_drift, 0.0]))
        T_b = sim3.pose(sim3.inverse(T_true) @ T_a @ T_offset @ R_drift)
        poses_by_agent['robot_01'][sid] = T_a
        poses_by_agent['robot_02'][sid] = T_b
        paths_by_agent['robot_01'][sid] = x
        paths_by_agent['robot_02'][sid] = x

        M_uv = T_offset
        candidates.append({
            'agent_a': 'robot_01',
            'submap_a': sid,
            'agent_b': 'robot_02',
            'submap_b': sid,
            'T_a_b': sim3.pose(M_uv),
            'scale': 1.0,
            'confidence': 0.9,
        })

    # Verify origin-projected comparison would have failed between first and last submap!
    T0 = implied_agent_transform(
        poses_by_agent['robot_01']['000000'],
        poses_by_agent['robot_02']['000000'],
        candidates[0]['T_a_b'],
        candidates[0]['scale'],
    )
    T_last = implied_agent_transform(
        poses_by_agent['robot_01'][f'{n_inliers - 1:06d}'],
        poses_by_agent['robot_02'][f'{n_inliers - 1:06d}'],
        candidates[-1]['T_a_b'],
        candidates[-1]['scale'],
    )
    assert not are_consistent(T0, T_last, max_translation_m=0.5)

    # Append false outliers with wrong translations.
    for j in range(5):
        bad_T = np.eye(4)
        bad_T[0, 3] = 8.0 + j
        sid = f'{j:06d}'
        candidates.append({
            'agent_a': 'robot_01',
            'submap_a': sid,
            'agent_b': 'robot_02',
            'submap_b': sid,
            'T_a_b': bad_T,
            'scale': 1.0,
            'confidence': 0.99,
        })

    t0 = time.monotonic()
    accepted, rejected = select_consistent_set(
        candidates,
        poses_by_agent,
        min_clique_size=2,
        paths_by_agent=paths_by_agent,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert accepted == list(range(n_inliers))
    assert set(rejected.keys()) == set(range(n_inliers, n_inliers + 5))


def test_transform_tum_trajectory_by_submaps_interpolates_nonrigid_corrections(tmp_path):
    from accord.multi_agent.report import transform_tum_trajectory_by_submaps

    src = tmp_path / 'local.tum'
    dst = tmp_path / 'global.tum'
    lines = []
    for k in range(5):
        T_local = np.eye(4)
        T_local[0, 3] = float(k)
        lines.append(tum_line(1.0 + 0.5 * k, T_local))
    src.write_text(''.join(lines), encoding='utf-8')

    # Submap 0 has identity correction; submap 1 at t=3.0 has a +1.0m Y correction and +10 deg yaw.
    T_Ai_0 = np.eye(4)
    T_G_0 = np.eye(4)
    T_Ai_1 = np.eye(4)
    T_Ai_1[0, 3] = 4.0
    C_1 = sim3.exp(np.array([0.0, 1.0, 0.0, 0.0, 0.0, np.radians(10.0), 0.0]))
    T_G_1 = C_1 @ T_Ai_1

    submap_entries = [
        {'timestamp': 1.0, 'T_Ai_submap': T_Ai_0.tolist(), 'T_G_submap': T_G_0.tolist()},
        {'timestamp': 3.0, 'T_Ai_submap': T_Ai_1.tolist(), 'T_G_submap': T_G_1.tolist()},
    ]
    transform_tum_trajectory_by_submaps(src, dst, submap_entries)

    rows = [list(map(float, ln.split())) for ln in dst.read_text(encoding='utf-8').splitlines() if ln.strip()]
    assert len(rows) == 5
    # At t=1.0: correction is identity -> (0, 0, 0)
    np.testing.assert_allclose(rows[0][1:4], [0.0, 0.0, 0.0], atol=1e-6)
    # At t=3.0: matches T_G_1 position
    np.testing.assert_allclose(rows[4][1:4], T_G_1[:3, 3], atol=1e-6)
    # At midpoint t=2.0: Y shift is halfway (~0.5 m) in correction translation
    assert 0.4 < rows[2][2] < 1.1


def test_pose_guided_stage2_reclaims_early_cluster_and_discovers_spatial_pairs(tmp_path, matcher, mapping):
    from accord.multi_agent.descriptors import extract_submap_features
    from accord.multi_agent.registration import find_pose_guided_constraints
    from accord.multi_agent.session import AgentSpec

    T_G_Ab_true = sim3.exp(np.array([2.0, -1.0, 0.2, 0.0, 0.0, np.radians(20.0), 0.0]))
    cols = [10, 16, 22, 28, 34, 40]
    run_a = tmp_path / 'run_a'
    run_b = tmp_path / 'run_b'
    _make_dotted_agent_run(run_a, 'robot_01', 'run_01', columns=cols, T_G_Ai=None)
    _make_dotted_agent_run(run_b, 'robot_02', 'run_02', columns=cols, T_G_Ai=T_G_Ab_true)

    descriptors = {'robot_01': {}, 'robot_02': {}}
    global_poses = {'robot_01': {}, 'robot_02': {}}
    local_poses = {'robot_01': {}, 'robot_02': {}}
    paths = {'robot_01': {}, 'robot_02': {}}
    for aid, run, T_agent in (('robot_01', run_a, np.eye(4)), ('robot_02', run_b, T_G_Ab_true)):
        idx = json.loads((run / 'map' / 'map_index.json').read_text(encoding='utf-8'))['submaps']
        for k, (sid, entry) in enumerate(sorted(idx.items())):
            with np.load(run / 'map' / entry['file'], allow_pickle=False) as sm_arc:
                sm = {key: sm_arc[key].copy() for key in sm_arc.files}
            descriptors[aid][sid] = extract_submap_features(sm, 0, matcher, mapping)
            T_loc = np.array(entry['T_map_submap'], float)
            local_poses[aid][sid] = T_loc
            global_poses[aid][sid] = T_agent @ T_loc
            paths[aid][sid] = float(k)

    # Simulate Stage-1 accepted constraints only on the tail submaps (000004, 000005),
    # while (000000, 000001) were falsely dropped as pcm_inconsistent, plus one corrupt outlier (000002 -> 000002).
    accepted_s1 = []
    for k in (4, 5):
        sid = f'{k:06d}'
        accepted_s1.append({
            'source': f'robot_01/{sid}',
            'target': f'robot_02/{sid}',
            'agent_a': 'robot_01',
            'submap_a': sid,
            'agent_b': 'robot_02',
            'submap_b': sid,
            'T_source_target': np.eye(4).tolist(),
        })
    bad_rel = np.eye(4)
    bad_rel[0, 3] = 8.0
    rejected_s1 = [
        {
            'agent_a': 'robot_01',
            'submap_a': '000000',
            'agent_b': 'robot_02',
            'submap_b': '000000',
            'reason': 'pcm_inconsistent',
            'similarity': 0.95,
            'T_source_target': np.eye(4).tolist(),
        },
        {
            'agent_a': 'robot_01',
            'submap_a': '000001',
            'agent_b': 'robot_02',
            'submap_b': '000001',
            'reason': 'pcm_inconsistent',
            'similarity': 0.94,
            'T_source_target': np.eye(4).tolist(),
        },
        {
            'agent_a': 'robot_01',
            'submap_a': '000002',
            'agent_b': 'robot_02',
            'submap_b': '000002',
            'reason': 'pcm_inconsistent',
            'similarity': 0.90,
            'T_source_target': bad_rel.tolist(),
        },
    ]

    agents = [
        AgentSpec('robot_01', 'run_01', run_a, 'odom_1', 'ns', 'm', 'right', False),
        AgentSpec('robot_02', 'run_02', run_b, 'odom_2', 'ns', 'm', 'right', False),
    ]
    res = find_pose_guided_constraints(
        agents,
        global_poses,
        local_poses,
        paths,
        descriptors,
        matcher,
        mapping,
        accepted_s1,
        rejected_s1,
        max_distance_m=1.5,
        max_angle_deg=35.0,
        top_k=2,
        min_local_support=1,
    )

    acc_keys = {(r['agent_a'], r['submap_a'], r['agent_b'], r['submap_b']) for r in res['accepted']}
    assert ('robot_01', '000000', 'robot_02', '000000') in acc_keys
    assert ('robot_01', '000001', 'robot_02', '000001') in acc_keys
    assert ('robot_01', '000000', 'robot_02', '000000') in res['reclaimed_pairs']
    assert ('robot_01', '000001', 'robot_02', '000001') in res['reclaimed_pairs']
    # Verify all accepted records carry points_a / points_b and match true relative pose between submaps.
    assert all('points_a' in r and len(r['points_a']) > 10 for r in res['accepted'])
    for r in res['accepted']:
        T_expected = sim3.inverse(global_poses[r['agent_a']][r['submap_a']]) @ global_poses[r['agent_b']][r['submap_b']]
        delta = sim3.log(sim3.inverse(T_expected) @ np.array(r['T_source_target']))
        assert np.linalg.norm(delta[:3]) < 0.02


def test_retrieve_candidates_handles_empty_fallback_descriptor_shapes():
    from accord.multi_agent.descriptors import GLOBAL_DESCRIPTOR_BINS, compute_global_descriptor
    from accord.multi_agent.retrieval import retrieve_candidates

    # Simulate XFeat 64-D (320-D VLAD-lite) mixed with an empty/dark submap (2048-D zero fallback).
    rng = np.random.default_rng(11)
    desc_valid = rng.normal(size=(20, 64)).astype(np.float32)
    g_valid = compute_global_descriptor(desc_valid)
    g_empty = compute_global_descriptor(None)
    assert g_valid.shape == (320,) and g_empty.shape == (GLOBAL_DESCRIPTOR_BINS,)

    agent_descriptors = {
        'iphone': {'000000': {'global_descriptor': g_empty}, '000001': {'global_descriptor': g_valid}},
        'samsung': {'000000': {'global_descriptor': g_valid}, '000001': {'global_descriptor': g_empty}},
    }
    cands = retrieve_candidates(agent_descriptors, top_k=3, min_similarity=0.5)
    assert len(cands) == 1
    assert cands[0]['submap_a'] == '000001' and cands[0]['submap_b'] == '000000'
