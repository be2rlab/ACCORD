"""Tests for P2 uncertainty-aware PCM (tangent-space propagation, conditioning, clique verification)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from accord.mapper import sim3
from accord.multi_agent.pcm import (
    _canonical_match,
    _find_best_clique_with_stats,
    evaluate_pair_consistency,
    select_consistent_set,
)


def _exact_cycle_setup(scale_a=1.25, scale_b=0.82):
    T_true = sim3.exp(np.array([2.2, -1.3, 0.4, 0.05, -0.04, np.radians(28.0), np.log(1.18)]))
    Ta1 = sim3.exp(np.array([0.0, 0.0, 0.0, 0.02, -0.01, 0.1, np.log(scale_a)]))
    Ta2 = sim3.exp(np.array([4.0, 1.2, -0.3, -0.03, 0.05, 0.4, np.log(scale_a * 1.04)]))
    Tb1 = sim3.exp(np.array([1.0, -0.5, 0.1, 0.01, 0.02, -0.2, np.log(scale_b)]))
    Tb2 = sim3.exp(np.array([4.8, 0.9, -0.2, -0.02, 0.04, 0.15, np.log(scale_b * 0.96)]))
    M1 = sim3.inverse(Ta1) @ T_true @ Tb1
    M2 = sim3.inverse(Ta2) @ T_true @ Tb2
    return T_true, Ta1, Ta2, Tb1, Tb2, M1, M2


def test_uncertainty_pcm_exact_cycle_nonunit_scale_and_direction_invariance():
    _, Ta1, Ta2, Tb1, Tb2, M1, M2 = _exact_cycle_setup()
    # Perturb M2 slightly so residual & d2 are strictly nonzero for direction-flip invariance test.
    M2_noisy = M2 @ sim3.exp(np.array([0.06, -0.04, 0.02, 0.005, -0.004, 0.008, 0.01]))
    cov1 = np.diag([0.04, 0.03, 0.05, 1e-3, 1.2e-3, 0.8e-3, 4e-4])
    cov2 = np.diag([0.05, 0.06, 0.02, 0.9e-3, 1.1e-3, 1.4e-3, 5e-4])

    poses = {'robot_01': {'000000': Ta1, '000001': Ta2}, 'robot_02': {'000000': Tb1, '000001': Tb2}}

    # Exact noise-free cycle has d2 == 0.
    _, r_exact = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000000', 'agent_b': 'robot_02', 'submap_b': '000000', 'T_source_target': M1, 'covariance': cov1}, poses)
    _, r_exact2 = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2, 'covariance': cov2}, poses)
    res_exact = evaluate_pair_consistency(r_exact, r_exact2, pcm_mode='uncertainty')
    assert res_exact['consistent'] is True
    assert res_exact['d2'] < 1e-12

    # Forward direction vs flipped direction (b->a with inv(M) and transported covariance) must give identical d2!
    _, f1 = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000000', 'agent_b': 'robot_02', 'submap_b': '000000', 'T_source_target': M1, 'covariance': cov1}, poses)
    _, f2 = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2_noisy, 'covariance': cov2}, poses)
    res_fwd = evaluate_pair_consistency(f1, f2, pcm_mode='uncertainty')

    _, b1 = _canonical_match({'agent_a': 'robot_02', 'submap_a': '000000', 'agent_b': 'robot_01', 'submap_b': '000000', 'T_source_target': sim3.inverse(M1), 'covariance': sim3.adjoint(M1) @ cov1 @ sim3.adjoint(M1).T}, poses)
    _, b2 = _canonical_match({'agent_a': 'robot_02', 'submap_a': '000001', 'agent_b': 'robot_01', 'submap_b': '000001', 'T_source_target': sim3.inverse(M2_noisy), 'covariance': sim3.adjoint(M2_noisy) @ cov2 @ sim3.adjoint(M2_noisy).T}, poses)
    res_rev = evaluate_pair_consistency(b1, b2, pcm_mode='uncertainty')

    assert res_fwd['d2'] > 0.0
    assert res_fwd['d2'] == pytest.approx(res_rev['d2'], rel=1e-9, abs=1e-9)


def test_uncertainty_pcm_jacobian_propagation_matches_finite_differences():
    _, Ta1, Ta2, Tb1, Tb2, M1, M2 = _exact_cycle_setup()
    M2 = M2 @ sim3.exp(np.array([0.08, -0.05, 0.03, 0.02, -0.015, 0.03, 0.02]))
    Oa = sim3.inverse(Ta1) @ Ta2
    Ob = sim3.inverse(Tb2) @ Tb1
    C0 = Oa @ M2 @ Ob @ sim3.inverse(M1)
    r0 = sim3.log(C0)
    _, J_r_inv = sim3.log_jacobians(r0)
    M1_inv = sim3.inverse(M1)
    Ob_M1i = Ob @ M1_inv

    J_oa = J_r_inv @ sim3.adjoint(sim3.inverse(M2 @ Ob_M1i))
    J_m2 = J_r_inv @ sim3.adjoint(sim3.inverse(Ob_M1i))
    J_ob = J_r_inv @ sim3.adjoint(M1)
    J_m1 = -J_r_inv @ sim3.adjoint(M1)

    eps = 1e-6
    for name, J_analytic, eval_fn in (
        ('Oa', J_oa, lambda e: sim3.log((Oa @ sim3.exp(e)) @ M2 @ Ob @ M1_inv)),
        ('M2', J_m2, lambda e: sim3.log(Oa @ (M2 @ sim3.exp(e)) @ Ob @ M1_inv)),
        ('Ob', J_ob, lambda e: sim3.log(Oa @ M2 @ (Ob @ sim3.exp(e)) @ M1_inv)),
        ('M1', J_m1, lambda e: sim3.log(Oa @ M2 @ Ob @ sim3.inverse(M1 @ sim3.exp(e)))),
    ):
        J_num = np.zeros((7, 7), dtype=float)
        for k in range(7):
            step = np.zeros(7)
            step[k] = eps
            J_num[:, k] = (eval_fn(step) - eval_fn(-step)) / (2.0 * eps)
        np.testing.assert_allclose(J_analytic, J_num, atol=1e-5, err_msg=f'Jacobian mismatch for {name}')


def test_uncertainty_pcm_rejects_pure_scale_error_huge_variance_outlier_and_degenerate_cov():
    _, Ta1, Ta2, Tb1, Tb2, M1, M2 = _exact_cycle_setup(scale_a=1.0, scale_b=1.0)
    poses = {'robot_01': {'000000': Ta1, '000001': Ta2}, 'robot_02': {'000000': Tb1, '000001': Tb2}}

    # 1. Pure scale error (0 trans/rot error, 0.25 log-scale error).
    M2_scale_bad = M2.copy()
    M2_scale_bad[:3, :3] *= np.exp(0.25)
    _, r1 = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000000', 'agent_b': 'robot_02', 'submap_b': '000000', 'T_source_target': M1}, poses)
    _, r2_scale = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2_scale_bad}, poses)
    res_scale = evaluate_pair_consistency(r1, r2_scale, pcm_mode='uncertainty')
    assert res_scale['consistent'] is False
    assert res_scale['reason'] == 'abs_cap'

    # 2. Huge translational outlier with artificially enormous variance must STILL be rejected by abs_cap!
    M2_huge = M2.copy()
    M2_huge[0, 3] += 10.0
    huge_cov = np.eye(7) * 1e6
    _, r2_huge = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2_huge, 'covariance': huge_cov}, poses)
    res_huge = evaluate_pair_consistency(r1, r2_huge, pcm_mode='uncertainty')
    assert res_huge['consistent'] is False
    assert res_huge['reason'] == 'abs_cap'

    # 3. Singular / negative-eigenvalue covariance is conditioned cleanly to finite d2; NaN covariance is safely rejected.
    sing_cov = np.zeros((7, 7))
    sing_cov[0, 0] = -1e-2
    _, r2_sing = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2, 'covariance': sing_cov}, poses)
    res_sing = evaluate_pair_consistency(r1, r2_sing, pcm_mode='uncertainty')
    assert res_sing['d2'] is not None and np.isfinite(res_sing['d2'])

    nan_cov = np.full((7, 7), np.nan)
    _, r2_nan = _canonical_match({'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2, 'covariance': nan_cov}, poses)
    res_nan = evaluate_pair_consistency(r1, r2_nan, pcm_mode='uncertainty')
    assert res_nan['consistent'] is False
    assert res_nan['reason'] == 'invalid_nonfinite'


def test_uncertainty_pcm_distinguishes_same_residual_by_confidence_and_reports_proxy():
    _, Ta1, Ta2, Tb1, Tb2, M1, M2 = _exact_cycle_setup(scale_a=1.0, scale_b=1.0)
    poses = {'robot_01': {'000000': Ta1, '000001': Ta2}, 'robot_02': {'000000': Tb1, '000001': Tb2}}
    # Moderate residual (0.95 m, within abs cap).
    M2_mod = M2 @ sim3.exp(np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    # High-confidence / tight-proxy vs lower-confidence / loose-proxy (missing measured cov -> proxy).
    c1_tight = {'agent_a': 'robot_01', 'submap_a': '000000', 'agent_b': 'robot_02', 'submap_b': '000000', 'T_source_target': M1, 'inliers': 600, 'reprojection_rmse_px': 0.5, 'depth_log_spread': 0.01}
    c2_tight = {'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2_mod, 'inliers': 600, 'reprojection_rmse_px': 0.5, 'depth_log_spread': 0.01}
    c1_loose = {'agent_a': 'robot_01', 'submap_a': '000000', 'agent_b': 'robot_02', 'submap_b': '000000', 'T_source_target': M1, 'inliers': 30, 'reprojection_rmse_px': 3.0, 'depth_log_spread': 0.18, 'depth_median_m': 12.0, 'baseline_m': 2.0}
    c2_loose = {'agent_a': 'robot_01', 'submap_a': '000001', 'agent_b': 'robot_02', 'submap_b': '000001', 'T_source_target': M2_mod, 'inliers': 30, 'reprojection_rmse_px': 3.0, 'depth_log_spread': 0.18, 'depth_median_m': 12.0, 'baseline_m': 2.0}

    _, rt1 = _canonical_match(c1_tight, poses)
    _, rt2 = _canonical_match(c2_tight, poses)
    _, rl1 = _canonical_match(c1_loose, poses)
    _, rl2 = _canonical_match(c2_loose, poses)

    res_tight = evaluate_pair_consistency(rt1, rt2, pcm_mode='uncertainty')
    res_loose = evaluate_pair_consistency(rl1, rl2, pcm_mode='uncertainty')
    assert res_tight['d2'] > res_loose['d2']
    assert res_tight['consistent'] is False
    assert res_loose['consistent'] is True

    # Verify select_consistent_set reports proxy_fraction == 1.0 and deterministic results.
    cands = [dict(c1_loose, confidence=0.8), dict(c2_loose, confidence=0.8)]
    acc1, rej1, stats1 = select_consistent_set(cands, poses, pcm_mode='uncertainty', return_stats=True)
    acc2, rej2, stats2 = select_consistent_set(cands, poses, pcm_mode='uncertainty', return_stats=True)
    assert acc1 == acc2 == [0, 1] and rej1 == rej2 == {}
    assert stats1['proxy_fraction'] == 1.0
    assert stats1['d2_quantiles'] == stats2['d2_quantiles']


def test_small_graph_clique_matches_bruteforce_and_tracks_step_limit():
    rng = np.random.default_rng(7)
    n = 11
    for _ in range(10):
        upper = rng.random((n, n)) < 0.6
        adj = np.triu(upper, 1)
        adj = adj | adj.T
        weights = rng.uniform(0.1, 1.0, size=n).tolist()

        best, hit_limit, _ = _find_best_clique_with_stats(adj, weights, max_steps=200_000)
        assert hit_limit is False

        # Brute-force reference maximizing (size, round(weight, 9), -ids).
        bf_best = ()
        bf_key = (0, -float('inf'), ())
        for r in range(1, n + 1):
            for comb in itertools.combinations(range(n), r):
                if all(adj[a, b] for a, b in itertools.combinations(comb, 2)):
                    w = sum(weights[v] for v in comb)
                    key = (len(comb), round(w, 9), tuple(-v for v in comb))
                    if key > bf_key:
                        bf_key = key
                        bf_best = comb
        assert best == bf_best

    # Tiny step budget on dense graph triggers hit_step_limit=True.
    dense = np.ones((12, 12), dtype=bool)
    np.fill_diagonal(dense, False)
    _, hit_tiny, steps_tiny = _find_best_clique_with_stats(dense, [1.0] * 12, max_steps=5)
    assert hit_tiny is True and steps_tiny >= 5
