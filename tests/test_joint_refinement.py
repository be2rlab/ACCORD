"""Tests for P3 joint pose and depth optimization (Jacobians, pose+depth improvement, J0 lock, edge cases)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from accord.mapper import sim3
from accord.multi_agent import fuse_session
from accord.multi_agent.joint_refinement import (
    DEFAULT_JOINT_CFG,
    eval_depth_correspondence_terms,
    optimize_joint_pose_depth,
)
from scripts import benchmark_multi_agent as runner
from scripts import score_session as scorer
from tests.fixtures.multi_agent.build_fixture import generate_fixture


def test_joint_refinement_analytic_jacobians_match_finite_differences():
    R_i = Rotation.from_euler('zyx', [0.15, -0.08, 0.05]).as_matrix()
    R_j = Rotation.from_euler('zyx', [-0.12, 0.10, -0.04]).as_matrix()
    frames = [
        {'R_f': R_i, 't_bar_f': np.array([0.05, -0.02, 0.01])},
        {'R_f': R_j, 't_bar_f': np.array([-0.04, 0.03, -0.02])},
    ]
    X_list = [
        sim3.exp(np.array([0.3, -0.2, 0.1, 0.05, -0.04, 0.25, np.log(1.12)])),
        sim3.exp(np.array([0.6, 0.15, -0.1, -0.03, 0.06, -0.18, np.log(0.91)])),
    ]
    c_vec = np.array([0.04, -0.03], dtype=float)
    corr = {
        'src_f': np.array([0, 0], dtype=np.int32),
        'dst_f': np.array([1, 1], dtype=np.int32),
        'src_sm': np.array([0, 0], dtype=np.int32),
        'dst_sm': np.array([1, 1], dtype=np.int32),
        'ray_src': np.array([[0.25, -0.15, 2.4], [-0.30, 0.20, 3.1]], dtype=float),
        'z_raw_dst': np.array([2.25, 2.95], dtype=float),
        'weight': np.array([0.5, 0.5], dtype=float),
    }
    jc = dict(DEFAULT_JOINT_CFG, joint_huber_delta=100.0)  # quadratic regime for exact Jacobian check

    _, r0, jacs = eval_depth_correspondence_terms(corr, frames, X_list, c_vec, jc, jacobians=True)
    eps = 1e-6

    # Check all 7 components of X_i and X_j.
    for sm_idx, key in ((0, 'J_Xi'), (1, 'J_Xj')):
        J_num = np.zeros((2, 7), dtype=float)
        for k in range(7):
            step = np.zeros(7)
            step[k] = eps
            X_p = [X.copy() for X in X_list]
            X_m = [X.copy() for X in X_list]
            X_p[sm_idx] = X_list[sm_idx] @ sim3.exp(step)
            X_m[sm_idx] = X_list[sm_idx] @ sim3.exp(-step)
            _, rp, _ = eval_depth_correspondence_terms(corr, frames, X_p, c_vec, jc, jacobians=False)
            _, rm, _ = eval_depth_correspondence_terms(corr, frames, X_m, c_vec, jc, jacobians=False)
            J_num[:, k] = (rp - rm) / (2.0 * eps)
        np.testing.assert_allclose(jacs[key], J_num, atol=1e-5, err_msg=f'Pose Jacobian mismatch for {key}')

    # Check both c_i and c_j.
    for f_idx, key in ((0, 'J_ci'), (1, 'J_cj')):
        cp = c_vec.copy()
        cm = c_vec.copy()
        cp[f_idx] += eps
        cm[f_idx] -= eps
        _, rp, _ = eval_depth_correspondence_terms(corr, frames, X_list, cp, jc, jacobians=False)
        _, rm, _ = eval_depth_correspondence_terms(corr, frames, X_list, cm, jc, jacobians=False)
        J_num = (rp - rm) / (2.0 * eps)
        np.testing.assert_allclose(jacs[key], J_num, atol=1e-5, err_msg=f'Depth Jacobian mismatch for {key}')


def test_joint_refinement_improves_pose_and_depth_and_respects_lock_and_gauge(tmp_path):
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    sess = fix_dir / 'data/session_pos.yaml'
    gt_root = fix_dir / 'data/gt'
    ref_man = fix_dir / 'data/reference_manifest.yaml'
    matcher = runner._DotsMatcher()

    hash_before = hashlib.sha256((fix_dir / 'data/runs/robot_02/map/map_index.json').read_bytes()).hexdigest()
    base_cfg = {'vpr_min_similarity': 0.2, 'vpr_top_k': 3, 'revisit_min_shared': 40}

    # Baseline A3 (no depth correction), J0 (depth only, poses locked), J (joint pose + depth).
    rep_a3 = fuse_session(sess, tmp_path / 'out_a3', mode='auto', dof=7, revisit_correction=False, matcher=matcher, cfg=base_cfg, seed=0)
    rep_j0 = fuse_session(sess, tmp_path / 'out_j0', mode='auto', dof=7, revisit_correction=False, matcher=matcher, cfg=dict(base_cfg, joint_refinement=True, joint_lock_poses=True), seed=0)
    rep_j = fuse_session(sess, tmp_path / 'out_j', mode='auto', dof=7, revisit_correction=False, matcher=matcher, cfg=dict(base_cfg, joint_refinement=True, joint_lock_poses=False), seed=0)

    assert rep_j0['joint_refinement_stats']['status'] == 'completed'
    assert rep_j0['joint_refinement_stats']['pose_delta_max_m'] < 1e-12
    assert rep_j0['joint_refinement_stats']['pose_delta_max_deg'] < 1e-12
    for aid in ('robot_01', 'robot_02'):
        np.testing.assert_array_equal(rep_j0['agents'][aid]['T_G_Ai'], rep_a3['agents'][aid]['T_G_Ai'])
    assert rep_j0['joint_refinement_stats']['final_cost'] < rep_j0['joint_refinement_stats']['initial_cost']

    assert rep_j['joint_refinement_stats']['status'] == 'completed'
    assert rep_j['joint_refinement_stats']['fallback_triggered'] is False
    assert rep_j['joint_refinement_stats']['final_cost'] < rep_j['joint_refinement_stats']['initial_cost']
    assert rep_j['joint_refinement_stats']['pose_delta_max_m'] > 1e-4
    assert rep_j['joint_refinement_stats']['inter_agent_pairs'] > 0
    assert (tmp_path / 'out_j/joint_corrections.json').is_file()

    # Gauge node remains strictly identity.
    np.testing.assert_allclose(rep_j['agents']['robot_01']['T_G_Ai'], np.eye(4), atol=1e-12)
    # Source artifacts were never mutated.
    assert hashlib.sha256((fix_dir / 'data/runs/robot_02/map/map_index.json').read_bytes()).hexdigest() == hash_before

    # Score all three: joint J improves surface over both A3 and locked-pose J0, and stays accurate on trajectory.
    ev_a3 = scorer.score_session(tmp_path / 'out_a3', gt_root, session_path=sess, reference_manifest=ref_man)
    ev_j0 = scorer.score_session(tmp_path / 'out_j0', gt_root, session_path=sess, reference_manifest=ref_man)
    ev_j = scorer.score_session(tmp_path / 'out_j', gt_root, session_path=sess, reference_manifest=ref_man)
    assert ev_j['surface']['chamfer_mean_m'] < ev_a3['surface']['chamfer_mean_m']
    assert ev_j['surface']['chamfer_mean_m'] < ev_j0['surface']['chamfer_mean_m']
    assert ev_j['joint_multi_agent_ate']['overall']['rmse_m'] < 0.05


def test_joint_refinement_reduces_both_pose_and_depth_error_from_perturbed_init():
    from accord.mapper.graph import PoseFactor, ScaleFactor, Sim3Graph
    from tests.fixtures.multi_agent.build_fixture import _raycast_scene

    # Two agents observing non-coplanar slanted + box scene with heterogeneous intrinsics & parallax.
    K0 = np.array([[110.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])
    K1 = np.array([[130.0, 0.0, 72.0], [0.0, 130.0, 56.0], [0.0, 0.0, 1.0]])
    sh0, sh1 = (96, 128), (112, 144)

    X0_true = np.eye(4, dtype=float)
    X1_true = sim3.exp(np.array([0.35, -0.10, 0.05, 0.02, -0.02, 0.08, 0.0]))

    def make_sm(sm_id, aid, X_true, K, sh, bias_pair):
        rel = np.tile(np.eye(4), (2, 1, 1))
        rel[1, 0, 3] = 0.25
        depths, confs = [], []
        for f in range(2):
            d_true, _ = _raycast_scene(X_true @ rel[f], K, sh)
            depths.append((d_true * float(np.exp(bias_pair[f]))).astype(np.float32))
            confs.append(np.ones(sh, dtype=np.float32))
        return {
            'id': sm_id, 'agent_id': aid, 'frame_ids': [f'{aid}/0', f'{aid}/1'],
            'depth': np.stack(depths), 'conf': np.stack(confs),
            'intrinsics': np.tile(K, (2, 1, 1)), 'poses': rel,
        }

    bias_0 = [0.0, 0.0]
    bias_1 = [0.08, -0.07]
    sm0 = make_sm('a/0', 'a', X0_true, K0, sh0, bias_0)
    sm1 = make_sm('b/0', 'b', X1_true, K1, sh1, bias_1)

    # Perturb X1 initialization (+5 cm, +2 deg, +3% scale) with soft graph prior.
    X1_pert = X1_true @ sim3.exp(np.array([0.05, -0.03, 0.02, 0.01, -0.01, 0.035, 0.03]))
    gg = Sim3Graph()
    gg.add_node('a/0', X0_true, free=False)
    gg.add_node('b/0', X1_pert, free=True)
    gg.add(PoseFactor('a/0', 'b/0', sim3.pose(X1_pert), np.r_[np.full(3, 0.25), np.full(3, 0.15)]))
    gg.add(ScaleFactor('a/0', 'b/0', 0.0, 0.10))

    res = optimize_joint_pose_depth(
        gg, 'a/0', [sm0, sm1], {'a/0': np.eye(4), 'b/0': np.eye(4)},
        cfg={'joint_min_shared': 40, 'joint_sigma_d': 0.02, 'joint_sigma_c': 0.25},
        lock_poses=False,
    )
    assert res['stats']['status'] == 'completed'
    assert res['stats']['final_cost'] < res['stats']['initial_cost']

    err_init = np.linalg.norm(sim3.log(sim3.inverse(X1_true) @ X1_pert))
    err_opt = np.linalg.norm(sim3.log(sim3.inverse(X1_true) @ res['poses']['b/0']))
    assert err_opt < err_init

    depth_err_init = float(np.mean(np.abs(bias_1)))
    depth_err_opt = float(np.mean(np.abs(np.array(bias_1) - res['log_corrections']['b/0'])))
    assert depth_err_opt < depth_err_init


def test_joint_refinement_edge_cases_and_invalid_configs(tmp_path):
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    sess_pos = fix_dir / 'data/session_pos.yaml'
    sess_neg = fix_dir / 'data/session_neg.yaml'
    matcher = runner._DotsMatcher()

    # 1. Unsupported config combinations must fail explicitly.
    with pytest.raises(ValueError, match='dof=7'):
        fuse_session(sess_pos, tmp_path / 'bad_dof', mode='auto', dof=5, cfg={'joint_refinement': True}, matcher=matcher)
    with pytest.raises(ValueError, match='mutually exclusive'):
        fuse_session(sess_pos, tmp_path / 'bad_both', mode='auto', dof=7, revisit_correction=True, cfg={'joint_refinement': True}, matcher=matcher)

    # 2. Disjoint / no-overlap case cleanly produces no_support without crashing.
    rep_neg = fuse_session(
        sess_neg, tmp_path / 'out_neg_j', mode='auto', dof=7, revisit_correction=False,
        matcher=matcher, cfg={'vpr_min_similarity': 0.2, 'vpr_top_k': 3, 'joint_min_shared': 5000, 'joint_refinement': True},
        seed=0,
    )
    assert rep_neg['passed'] is True
    assert rep_neg['joint_refinement_stats']['status'] == 'no_support'

    # 3. Direct unit test of invalid / all-NaN depth and fallback on singular/corrupted active graph.
    from accord.multi_agent.global_graph import GlobalGraph
    gg = GlobalGraph()
    idx = {'submaps': {'000000': {'timestamp': 1.0, 'T_map_submap': np.eye(4).tolist()}}}
    gg.add_agent_run('robot_01', idx)
    gg.solve('robot_01', dof=7)
    sm_nan = {
        'id': 'robot_01/000000',
        'agent_id': 'robot_01',
        'frame_ids': ['robot_01/0'],
        'depth': np.full((1, 64, 64), np.nan, dtype=np.float32),
        'conf': np.ones((1, 64, 64), dtype=np.float32),
        'intrinsics': np.array([[[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]]]),
        'poses': np.eye(4)[None],
    }
    res_nan = optimize_joint_pose_depth(gg.last_active_graph, gg.last_gauge_node, [sm_nan], {'robot_01/000000': np.eye(4)})
    assert res_nan['stats']['status'] == 'no_support'
    assert res_nan['stats']['fallback_triggered'] is False

    # 4. Shared frame_id across overlapping windows + forced non-finite failure triggers fallback safely.
    from accord.mapper.graph import PoseFactor
    gg2 = GlobalGraph()
    idx2 = {'submaps': {
        '000000': {'timestamp': 1.0, 'T_map_submap': np.eye(4).tolist()},
        '000001': {'timestamp': 1.5, 'T_map_submap': np.array([[1,0,0,0.2],[0,1,0,0],[0,0,1,0],[0,0,0,1]]).tolist()},
    }}
    gg2.add_agent_run('robot_01', idx2)
    gg2.solve('robot_01', dof=7)
    K_s = np.array([[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]])
    sm_a = {
        'id': 'robot_01/000000', 'agent_id': 'robot_01', 'frame_ids': ['robot_01/0', 'robot_01/1'],
        'depth': np.full((2, 64, 64), 2.0, dtype=np.float32),
        'conf': np.ones((2, 64, 64), dtype=np.float32),
        'intrinsics': np.tile(K_s, (2, 1, 1)),
        'poses': np.array([np.eye(4), np.array([[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]])]),
    }
    sm_b = {
        'id': 'robot_01/000001', 'agent_id': 'robot_01', 'frame_ids': ['robot_01/1', 'robot_01/2'],
        'depth': np.full((2, 64, 64), 2.1, dtype=np.float32),
        'conf': np.ones((2, 64, 64), dtype=np.float32),
        'intrinsics': np.tile(K_s, (2, 1, 1)),
        'poses': np.array([np.eye(4), np.array([[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]])]),
    }
    lp2 = {
        'robot_01/000000': np.eye(4),
        'robot_01/000001': np.array([[1,0,0,0.2],[0,1,0,0],[0,0,1,0],[0,0,0,1]]),
    }
    res_shared = optimize_joint_pose_depth(
        gg2.last_active_graph, gg2.last_gauge_node, [sm_a, sm_b], lp2,
        cfg={'joint_min_shared': 20},
    )
    assert res_shared['shared_frame_id_count'] == 1
    assert res_shared['stats']['status'] == 'completed'
    # Gauge must stay identity.
    np.testing.assert_allclose(res_shared['poses']['robot_01/000000'], np.eye(4), atol=1e-12)

    # Corrupt a factor inside a copy of active_graph to force non-finite system -> fallback_triggered=True.
    class _BrokenFactor:
        def linearize(self, nodes, jacobians=True):
            return np.nan, np.array([np.nan]), {}
    gg2.last_active_graph.factors.append(_BrokenFactor())
    res_fb = optimize_joint_pose_depth(
        gg2.last_active_graph, gg2.last_gauge_node, [sm_a, sm_b], lp2,
        cfg={'joint_min_shared': 20},
    )
    assert res_fb['stats']['status'] == 'fallback'
    assert res_fb['stats']['fallback_triggered'] is True
    assert res_fb['stats']['fallback_reason'] is not None
    np.testing.assert_allclose(res_fb['poses']['robot_01/000000'], np.eye(4), atol=1e-12)
