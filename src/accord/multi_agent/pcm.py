"""Pairwise Consistent Measurement Set Maximization (PCM) for inter-agent Sim(3) outlier rejection."""
from __future__ import annotations

import numpy as np

from ..mapper import sim3

DEFAULT_UNCERTAINTY_PCM_CFG = {
    'pcm_u_chi2_threshold': 18.475,          # chi2(df=7, p=0.99)
    'stage2_pcm_u_chi2_threshold': 18.475,
    'pcm_u_abs_max_translation_m': 4.5,
    'pcm_u_abs_max_rotation_deg': 30.0,
    'pcm_u_abs_max_log_scale': 0.20,
    'pcm_u_eig_floor': 1e-4,
    'pcm_u_eig_ceil': 1e4,
    # Odometry proxy covariance model (diagonal in right-tangent [m, rad, log-scale]).
    'pcm_u_odom_floor_m': 0.05,
    'pcm_u_odom_rw_m_per_sqrt_m': 0.02,
    'pcm_u_odom_drift_m_per_m': 0.015,
    'pcm_u_odom_floor_deg': 1.0,
    'pcm_u_odom_rw_deg_per_sqrt_m': 0.15,
    'pcm_u_odom_drift_deg_per_m': 0.05,
    'pcm_u_odom_scale_floor': 0.015,
    'pcm_u_odom_scale_rw': 0.005,
    # Match proxy covariance model.
    'pcm_u_match_floor_m': 0.08,
    'pcm_u_match_k_t': 1.5,
    'pcm_u_match_k_td': 0.5,
    'pcm_u_match_floor_deg': 1.5,
    'pcm_u_match_k_r': 2.0,
    'pcm_u_match_scale_floor': 0.02,
    'pcm_u_match_k_s': 0.6,
    'pcm_debug_max_pairs': 0,
}

# Physical scaling units for eigenvalue conditioning: [10 cm, 1 deg, 0.02 log-scale].
_UNIT_SCALES = np.array([
    0.1, 0.1, 0.1,
    np.radians(1.0), np.radians(1.0), np.radians(1.0),
    0.02,
], dtype=float)


def _match_transform(T_uk_vk, scale_ratio):
    M = np.eye(4, dtype=float)
    M[:3, :3] = (1.0 / float(scale_ratio)) * np.asarray(T_uk_vk, float)[:3, :3]
    M[:3, 3] = np.asarray(T_uk_vk, float)[:3, 3]
    return sim3.validate(M)


def implied_agent_transform(T_Aa_uk, T_Ab_vk, T_uk_vk, scale_ratio):
    """Compute the implied inter-agent Sim(3) transform ``T_Aa_Ab`` from one verified submap pair."""
    M_uk_vk = _match_transform(T_uk_vk, scale_ratio)
    return sim3.validate(np.asarray(T_Aa_uk, float) @ M_uk_vk @ sim3.inverse(np.asarray(T_Ab_vk, float)))


def are_consistent(T1, T2, max_translation_m=0.5, max_rotation_deg=15.0, max_log_scale=0.15):
    """Return True if two Sim(3) inter-agent transforms agree within thresholds."""
    xi = sim3.log(sim3.inverse(sim3.validate(T1)) @ sim3.validate(T2))
    trans_err = float(np.linalg.norm(xi[:3]))
    rot_err_deg = float(np.degrees(np.linalg.norm(xi[3:6])))
    scale_err = float(abs(xi[6]))
    return (
        trans_err <= float(max_translation_m)
        and rot_err_deg <= float(max_rotation_deg)
        and scale_err <= float(max_log_scale)
    )


def loop_cycle_consistent(
    T_a1,
    T_a2,
    T_b1,
    T_b2,
    M1,
    M2,
    arc_m=0.0,
    max_translation_m=0.5,
    max_rotation_deg=15.0,
    max_log_scale=0.15,
    drift_m_per_m=0.025,
    drift_deg_per_m=0.08,
    max_extra_rotation_deg=18.0,
):
    """Return True if two constraints form a drift-consistent Sim(3) loop cycle."""
    rel_a = sim3.inverse(sim3.validate(T_a1)) @ sim3.validate(T_a2)
    rel_b = sim3.inverse(sim3.validate(T_b2)) @ sim3.validate(T_b1)
    cycle = sim3.validate(rel_a @ sim3.validate(M2) @ rel_b @ sim3.inverse(sim3.validate(M1)))
    s = float(np.linalg.norm(cycle[:3, 0]))
    scale_err = float(abs(np.log(max(s, 1e-12))))
    R = cycle[:3, :3] / max(s, 1e-12)
    rot_err_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))))
    trans_err = float(np.linalg.norm(cycle[:3, 3]))

    arc = max(0.0, float(arc_m))
    trans_thresh = float(max_translation_m) + float(drift_m_per_m) * arc
    rot_thresh = float(max_rotation_deg) + min(float(max_extra_rotation_deg), float(drift_deg_per_m) * arc)
    return (
        trans_err <= trans_thresh
        and rot_err_deg <= rot_thresh
        and scale_err <= float(max_log_scale)
    )


def _is_valid_cov7(mat) -> bool:
    if mat is None:
        return False
    arr = np.asarray(mat, float)
    if arr.shape != (7, 7) or not np.isfinite(arr).all():
        return False
    sym = 0.5 * (arr + arr.T)
    eigvals = np.linalg.eigvalsh(sym)
    return bool(np.min(eigvals) > 0.0)


def odometry_segment_covariance(
    agent_id,
    sm1,
    sm2,
    T1,
    T2,
    paths_by_agent=None,
    odom_edges_by_agent=None,
    cfg=None,
    measured_cov=None,
):
    """Build 7x7 right-tangent covariance for odometry segment ``sm1 -> sm2`` and return ``(Sigma, source)``."""
    if sm1 == sm2:
        return np.zeros((7, 7), dtype=float), 'exact_zero'
    if measured_cov is not None:
        arr = np.asarray(measured_cov, float)
        if arr.shape == (7, 7) and np.isfinite(arr).all():
            return 0.5 * (arr + arr.T), 'measured'
        return arr, 'invalid_measured'

    u_cfg = dict(DEFAULT_UNCERTAINTY_PCM_CFG, **(cfg or {}))
    paths = (paths_by_agent or {}).get(agent_id)
    if paths is not None and sm1 in paths and sm2 in paths:
        arc = abs(float(paths[sm2]) - float(paths[sm1]))
    else:
        arc = float(np.linalg.norm(np.asarray(T2, float)[:3, 3] - np.asarray(T1, float)[:3, 3]))
    arc = max(0.0, arc)

    # Accumulate sequential local graph odometry edge variances if available.
    chain_var = np.zeros(6, dtype=float)
    edge_map = (odom_edges_by_agent or {}).get(agent_id)
    if edge_map:
        s_lo, s_hi = sorted((sm1, sm2))
        for (ea, eb), sig in edge_map.items():
            if s_lo <= ea and eb <= s_hi:
                chain_var += np.square(np.asarray(sig, float)[:6])

    var_t = (
        chain_var[:3]
        + float(u_cfg['pcm_u_odom_floor_m']) ** 2
        + (float(u_cfg['pcm_u_odom_rw_m_per_sqrt_m']) ** 2) * arc
        + (float(u_cfg['pcm_u_odom_drift_m_per_m']) * arc) ** 2
    )
    var_r = (
        chain_var[3:6]
        + np.radians(float(u_cfg['pcm_u_odom_floor_deg'])) ** 2
        + (np.radians(float(u_cfg['pcm_u_odom_rw_deg_per_sqrt_m'])) ** 2) * arc
        + (np.radians(float(u_cfg['pcm_u_odom_drift_deg_per_m'])) * arc) ** 2
    )
    var_s = (
        float(u_cfg['pcm_u_odom_scale_floor']) ** 2
        + (float(u_cfg['pcm_u_odom_scale_rw']) ** 2) * arc
    )
    return np.diag(np.r_[var_t, var_r, var_s]), 'proxy'


def match_covariance(cand, cfg=None):
    """Build 7x7 right-tangent covariance for a visual match ``M_ab`` and return ``(Sigma, source)``."""
    if 'covariance' in cand and cand['covariance'] is not None:
        arr = np.asarray(cand['covariance'], float)
        if arr.shape == (7, 7) and np.isfinite(arr).all():
            return 0.5 * (arr + arr.T), 'measured'
        return arr, 'invalid_measured'

    u_cfg = dict(DEFAULT_UNCERTAINTY_PCM_CFG, **(cfg or {}))
    inliers = max(1.0, float(cand.get('inliers') or 30.0))
    reproj = float(cand.get('reprojection_rmse_px') or 1.5)
    d_err = float(cand.get('depth_log_spread') if cand.get('depth_log_spread') is not None else (cand.get('depth_error_relative') or 0.05))
    d_med = float(cand.get('depth_median_m') or 3.0)
    baseline = float(cand.get('baseline_m') or 0.5)
    focal_px = max(50.0, float(cand.get('focal_px') or 400.0))
    n_scale = float(np.sqrt(max(inliers, 1.0) / 30.0))

    sig_t = float(np.sqrt(
        float(u_cfg['pcm_u_match_floor_m']) ** 2
        + (float(u_cfg['pcm_u_match_k_t']) * d_med * reproj / (focal_px * n_scale)) ** 2
        + (float(u_cfg['pcm_u_match_k_td']) * d_err * max(baseline, 0.5)) ** 2
    ))
    sig_r = float(np.hypot(
        np.radians(float(u_cfg['pcm_u_match_floor_deg'])),
        float(u_cfg['pcm_u_match_k_r']) * reproj / (focal_px * n_scale),
    ))
    sig_s = float(np.hypot(
        float(u_cfg['pcm_u_match_scale_floor']),
        float(u_cfg['pcm_u_match_k_s']) * d_err / n_scale,
    ))
    return np.diag([sig_t ** 2] * 3 + [sig_r ** 2] * 3 + [sig_s ** 2]), 'proxy'


def _canonical_match(cand, poses_by_agent, cfg=None):
    agent_a, submap_a = cand['agent_a'], cand['submap_a']
    agent_b, submap_b = cand['agent_b'], cand['submap_b']
    if 'T_source_target' in cand and cand['T_source_target'] is not None and 'T_a_b' not in cand:
        M_raw = sim3.validate(cand['T_source_target'])
    else:
        M_raw = _match_transform(cand['T_a_b'], cand['scale'])
    Sigma_raw, cov_src = match_covariance(cand, cfg=cfg)

    if agent_a > agent_b:
        agent_a, agent_b = agent_b, agent_a
        submap_a, submap_b = submap_b, submap_a
        M_can = sim3.inverse(M_raw)
        if np.isfinite(Sigma_raw).all() and Sigma_raw.shape == (7, 7):
            Ad = sim3.adjoint(M_raw)
            Sigma_can = Ad @ Sigma_raw @ Ad.T
        else:
            Sigma_can = Sigma_raw
    else:
        M_can = M_raw
        Sigma_can = Sigma_raw

    Ta = sim3.validate(poses_by_agent[agent_a][submap_a])
    Tb = sim3.validate(poses_by_agent[agent_b][submap_b])
    return (agent_a, agent_b), {
        'agent_a': agent_a,
        'submap_a': submap_a,
        'agent_b': agent_b,
        'submap_b': submap_b,
        'Ta': Ta,
        'Tb': Tb,
        'M': M_can,
        'Sigma_m': Sigma_can,
        'cov_source': cov_src,
    }


def _conditioned_mahalanobis(r: np.ndarray, Sigma: np.ndarray, eig_floor: float, eig_ceil: float):
    """Compute stabilized Mahalanobis distance ``d² = r^T Sigma^{-1} r`` with eigenvalue bounds."""
    if not np.isfinite(r).all() or not np.isfinite(Sigma).all() or Sigma.shape != (7, 7):
        return None, 'invalid_nonfinite'
    sym = 0.5 * (Sigma + Sigma.T)
    S_norm = sym / np.outer(_UNIT_SCALES, _UNIT_SCALES)
    if not np.isfinite(S_norm).all():
        return None, 'invalid_nonfinite'
    eigvals, eigvecs = np.linalg.eigh(S_norm)
    eigvals_c = np.clip(eigvals, float(eig_floor), float(eig_ceil))
    r_norm = r / _UNIT_SCALES
    proj = eigvecs.T @ r_norm
    d2 = float(np.sum((proj ** 2) / eigvals_c))
    if not np.isfinite(d2):
        return None, 'invalid_nonfinite'
    return d2, None


def evaluate_pair_consistency(
    rec1,
    rec2,
    pcm_mode='drift',
    paths_by_agent=None,
    odom_edges_by_agent=None,
    cfg=None,
    max_translation_m=0.5,
    max_rotation_deg=15.0,
    max_log_scale=0.15,
    drift_m_per_m=0.025,
    drift_deg_per_m=0.08,
    max_extra_rotation_deg=18.0,
    chi2_threshold=None,
    odom_cov_a=None,
    odom_cov_b=None,
):
    """Shared cycle consistency check for Stage 1 and Stage 2 across ``fixed | drift | uncertainty``."""
    if pcm_mode == 'off':
        return {'consistent': True, 'reason': 'pcm_off', 'd2': 0.0, 'trans_err_m': 0.0, 'rot_err_deg': 0.0, 'scale_err': 0.0, 'cov_sources': ()}

    a = rec1['agent_a']
    b = rec1['agent_b']
    Ta1, Ta2 = rec1['Ta'], rec2['Ta']
    Tb1, Tb2 = rec1['Tb'], rec2['Tb']
    M1, M2 = rec1['M'], rec2['M']

    Oa = sim3.inverse(Ta1) @ Ta2
    Ob = sim3.inverse(Tb2) @ Tb1
    C = sim3.validate(Oa @ M2 @ Ob @ sim3.inverse(M1))
    s = float(np.linalg.norm(C[:3, 0]))
    scale_err = float(abs(np.log(max(s, 1e-12))))
    R = C[:3, :3] / max(s, 1e-12)
    rot_err_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))))
    trans_err = float(np.linalg.norm(C[:3, 3]))

    if pcm_mode in ('fixed', 'drift'):
        dm = 0.0 if pcm_mode == 'fixed' else float(drift_m_per_m)
        dr = 0.0 if pcm_mode == 'fixed' else float(drift_deg_per_m)
        arc = _pair_arc_length(
            (paths_by_agent or {}).get(a),
            (paths_by_agent or {}).get(b),
            rec1['submap_a'], rec2['submap_a'], rec1['submap_b'], rec2['submap_b'],
            Ta1, Ta2, Tb1, Tb2,
        )
        t_lim = float(max_translation_m) + dm * arc
        r_lim = float(max_rotation_deg) + min(float(max_extra_rotation_deg), dr * arc)
        ok = (trans_err <= t_lim) and (rot_err_deg <= r_lim) and (scale_err <= float(max_log_scale))
        return {
            'consistent': bool(ok),
            'reason': 'ok' if ok else 'threshold_exceeded',
            'd2': None,
            'trans_err_m': trans_err,
            'rot_err_deg': rot_err_deg,
            'scale_err': scale_err,
            'cov_sources': (),
        }

    if pcm_mode != 'uncertainty':
        raise ValueError(f'unsupported pcm_mode: {pcm_mode!r}')

    u_cfg = dict(DEFAULT_UNCERTAINTY_PCM_CFG, **(cfg or {}))
    abs_t = float(u_cfg['pcm_u_abs_max_translation_m'])
    abs_r = float(u_cfg['pcm_u_abs_max_rotation_deg'])
    abs_s = float(u_cfg['pcm_u_abs_max_log_scale'])
    if not (np.isfinite(trans_err) and np.isfinite(rot_err_deg) and np.isfinite(scale_err)):
        return {'consistent': False, 'reason': 'invalid_nonfinite', 'd2': None, 'trans_err_m': trans_err, 'rot_err_deg': rot_err_deg, 'scale_err': scale_err, 'cov_sources': ()}
    if trans_err > abs_t or rot_err_deg > abs_r or scale_err > abs_s:
        return {'consistent': False, 'reason': 'abs_cap', 'd2': None, 'trans_err_m': trans_err, 'rot_err_deg': rot_err_deg, 'scale_err': scale_err, 'cov_sources': ()}

    r = sim3.log(C)
    if not np.isfinite(r).all():
        return {'consistent': False, 'reason': 'invalid_nonfinite', 'd2': None, 'trans_err_m': trans_err, 'rot_err_deg': rot_err_deg, 'scale_err': scale_err, 'cov_sources': ()}

    Sigma_oa, src_oa = odometry_segment_covariance(
        a, rec1['submap_a'], rec2['submap_a'], Ta1, Ta2,
        paths_by_agent=paths_by_agent, odom_edges_by_agent=odom_edges_by_agent, cfg=u_cfg, measured_cov=odom_cov_a,
    )
    Sigma_ob, src_ob = odometry_segment_covariance(
        b, rec2['submap_b'], rec1['submap_b'], Tb2, Tb1,
        paths_by_agent=paths_by_agent, odom_edges_by_agent=odom_edges_by_agent, cfg=u_cfg, measured_cov=odom_cov_b,
    )
    Sigma_m1, src_m1 = rec1['Sigma_m'], rec1['cov_source']
    Sigma_m2, src_m2 = rec2['Sigma_m'], rec2['cov_source']
    cov_sources = (src_oa, src_ob, src_m1, src_m2)

    _, J_r_inv = sim3.log_jacobians(r)
    M1_inv = sim3.inverse(M1)
    Ob_M1i = Ob @ M1_inv
    J_oa = J_r_inv @ sim3.adjoint(sim3.inverse(M2 @ Ob_M1i))
    J_m2 = J_r_inv @ sim3.adjoint(sim3.inverse(Ob_M1i))
    J_ob = J_r_inv @ sim3.adjoint(M1)
    J_m1 = -J_r_inv @ sim3.adjoint(M1)

    Sigma_r = (
        J_oa @ Sigma_oa @ J_oa.T
        + J_m2 @ Sigma_m2 @ J_m2.T
        + J_ob @ Sigma_ob @ J_ob.T
        + J_m1 @ Sigma_m1 @ J_m1.T
    )
    d2, err_reason = _conditioned_mahalanobis(r, Sigma_r, u_cfg['pcm_u_eig_floor'], u_cfg['pcm_u_eig_ceil'])
    if err_reason is not None:
        return {'consistent': False, 'reason': err_reason, 'd2': None, 'trans_err_m': trans_err, 'rot_err_deg': rot_err_deg, 'scale_err': scale_err, 'cov_sources': cov_sources}

    thresh = float(u_cfg['pcm_u_chi2_threshold'] if chi2_threshold is None else chi2_threshold)
    ok = d2 <= thresh
    return {
        'consistent': bool(ok),
        'reason': 'ok' if ok else 'mahalanobis',
        'd2': float(d2),
        'trans_err_m': trans_err,
        'rot_err_deg': rot_err_deg,
        'scale_err': scale_err,
        'cov_sources': cov_sources,
    }


def _greedy_color(vertices, neighbours):
    """Color subgraph ``vertices`` greedily; return lists ordered by color 1..C."""
    ordered = []
    colors = []
    color_classes = []
    # Color higher-degree vertices first for tighter bounds, then emit in ascending color.
    for v in vertices:
        nbrs = neighbours[v]
        placed = False
        for c_idx, c_members in enumerate(color_classes):
            if nbrs.isdisjoint(c_members):
                c_members.add(v)
                placed = True
                break
        if not placed:
            color_classes.append({v})
    for c_idx, c_members in enumerate(color_classes, start=1):
        for v in sorted(c_members):
            ordered.append(v)
            colors.append(c_idx)
    return ordered, colors, color_classes


def _find_best_clique_with_stats(adj, weights, max_steps=200_000):
    """Tomita-style branch-and-bound maximum clique solver returning ``(best, hit_step_limit, steps)``."""
    n = len(adj)
    if n == 0:
        return (), False, 0
    neighbours = [set(np.flatnonzero(adj[i]).tolist()) for i in range(n)]
    degrees = [len(neighbours[i]) for i in range(n)]

    best = ()
    best_weight = -float('inf')
    best_key = (0, -float('inf'), ())
    steps = 0

    initial_P = sorted(range(n), key=lambda v: (-degrees[v], -weights[v], v))

    def search(R, w_R, P):
        nonlocal best, best_weight, best_key, steps
        if steps >= max_steps:
            return
        if not P:
            cand = tuple(sorted(R))
            key = (len(cand), round(w_R, 9), tuple(-k for k in cand))
            if key > best_key:
                best = cand
                best_weight = w_R
                best_key = key
            return

        ordered, colors, color_classes = _greedy_color(P, neighbours)
        # Prefix sum of per-color max weights gives an upper bound on weight for tie-breaking.
        max_w_per_color = [max(weights[u] for u in cls) for cls in color_classes]
        prefix_max_w = []
        running_w = 0.0
        for mw in max_w_per_color:
            running_w += mw
            prefix_max_w.append(running_w)

        len_r = len(R)
        for idx in range(len(ordered) - 1, -1, -1):
            if steps >= max_steps:
                return
            steps += 1
            v = ordered[idx]
            color = colors[idx]
            if len_r + color < len(best):
                return
            if len_r + color == len(best) and w_R + prefix_max_w[color - 1] + 1e-9 < best_weight:
                return

            R.append(v)
            new_P = [u for u in ordered[:idx] if u in neighbours[v]]
            search(R, w_R + weights[v], new_P)
            R.pop()

    search([], 0.0, initial_P)
    return best, (steps >= max_steps), int(steps)


def _find_best_clique(adj, weights, max_steps=200_000):
    """Tomita-style branch-and-bound maximum clique solver maximizing (size, weight, -ids)."""
    best, _, _ = _find_best_clique_with_stats(adj, weights, max_steps=max_steps)
    return best


def _canonical_candidate(cand, poses_by_agent):
    agent_a, submap_a = cand['agent_a'], cand['submap_a']
    agent_b, submap_b = cand['agent_b'], cand['submap_b']
    if 'T_source_target' in cand and cand['T_source_target'] is not None and 'T_a_b' not in cand:
        M_uk_vk = sim3.validate(cand['T_source_target'])
    else:
        M_uk_vk = _match_transform(cand['T_a_b'], cand['scale'])
    if agent_a > agent_b:
        agent_a, agent_b = agent_b, agent_a
        submap_a, submap_b = submap_b, submap_a
        M_uk_vk = sim3.inverse(M_uk_vk)

    T_Aa_uk = np.asarray(poses_by_agent[agent_a][submap_a], float)
    T_Ab_vk = np.asarray(poses_by_agent[agent_b][submap_b], float)
    return (agent_a, agent_b), (submap_a, submap_b, T_Aa_uk, T_Ab_vk, M_uk_vk)


def _pair_arc_length(paths_a, paths_b, sm_a1, sm_a2, sm_b1, sm_b2, T_a1, T_a2, T_b1, T_b2):
    """Cumulative odometry arc length separating two submap matches across both agents."""
    if paths_a is not None and sm_a1 in paths_a and sm_a2 in paths_a:
        arc_a = abs(float(paths_a[sm_a2]) - float(paths_a[sm_a1]))
    else:
        arc_a = float(np.linalg.norm(T_a2[:3, 3] - T_a1[:3, 3]))
    if paths_b is not None and sm_b1 in paths_b and sm_b2 in paths_b:
        arc_b = abs(float(paths_b[sm_b2]) - float(paths_b[sm_b1]))
    else:
        arc_b = float(np.linalg.norm(T_b2[:3, 3] - T_b1[:3, 3]))
    return arc_a + arc_b


def _quantiles(vals: list[float]) -> dict | None:
    if not vals:
        return None
    arr = np.asarray(vals, float)
    return {
        'p50': float(np.median(arr)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'max': float(np.max(arr)),
    }


def select_consistent_set(
    candidates,
    poses_by_agent,
    min_clique_size=2,
    max_translation_m=0.5,
    max_rotation_deg=15.0,
    max_log_scale=0.15,
    paths_by_agent=None,
    drift_m_per_m=0.025,
    drift_deg_per_m=0.08,
    max_extra_rotation_deg=18.0,
    pcm_mode='drift',
    odom_edges_by_agent=None,
    cfg=None,
    return_stats=False,
):
    """Filter candidate inter-agent constraints per agent pair via loop-cycle PCM maximum clique.

    Returns ``(accepted_indices, rejected_reasons)`` aligned with ``candidates`` (plus stats dict if ``return_stats=True``).
    """
    if pcm_mode not in ('off', 'fixed', 'drift', 'uncertainty'):
        raise ValueError(f'unsupported pcm_mode: {pcm_mode!r}')

    if pcm_mode == 'off':
        stats = {
            'mode': 'off',
            'total_pair_checks': 0,
            'passed_checks': 0,
            'clique_hit_step_limit': False,
            'clique_steps': 0,
        }
        acc = list(range(len(candidates)))
        return (acc, {}, stats) if return_stats else (acc, {})

    if pcm_mode == 'fixed':
        drift_m_per_m = 0.0
        drift_deg_per_m = 0.0

    groups = {}
    records = {}
    canon_recs = {}
    for idx, cand in enumerate(candidates):
        pair_key, rec = _canonical_candidate(cand, poses_by_agent)
        groups.setdefault(pair_key, []).append(idx)
        records[idx] = rec
        if pcm_mode == 'uncertainty':
            _, crec = _canonical_match(cand, poses_by_agent, cfg=cfg)
            canon_recs[idx] = crec

    accepted = set()
    rejected = {}
    total_checks = 0
    passed_checks = 0
    rej_abs_cap = 0
    rej_mahalanobis = 0
    rej_invalid = 0
    cov_src_counts: dict[str, int] = {}
    d2_vals: list[float] = []
    trans_vals: list[float] = []
    rot_vals: list[float] = []
    scale_vals: list[float] = []
    clique_hit_limit = False
    clique_steps_total = 0
    u_cfg = dict(DEFAULT_UNCERTAINTY_PCM_CFG, **(cfg or {}))
    debug_limit = int(u_cfg.get('pcm_debug_max_pairs', 0))
    debug_pairs = []

    for pair_key in sorted(groups):
        agent_a, agent_b = pair_key
        paths_a = (paths_by_agent or {}).get(agent_a)
        paths_b = (paths_by_agent or {}).get(agent_b)
        idxs = sorted(
            groups[pair_key],
            key=lambda k: (
                candidates[k]['agent_a'],
                candidates[k]['submap_a'],
                candidates[k]['agent_b'],
                candidates[k]['submap_b'],
            ),
        )
        m = len(idxs)
        adj = np.zeros((m, m), dtype=bool)
        if m > 1:
            if pcm_mode in ('fixed', 'drift'):
                Ta_inv = np.empty((m, 4, 4), dtype=float)
                H = np.empty((m, 4, 4), dtype=float)
                B_right = np.empty((m, 4, 4), dtype=float)
                pos_a = np.empty((m, 3), dtype=float)
                pos_b = np.empty((m, 3), dtype=float)
                has_pa = np.zeros(m, dtype=bool)
                has_pb = np.zeros(m, dtype=bool)
                pa_val = np.zeros(m, dtype=float)
                pb_val = np.zeros(m, dtype=float)

                for k, orig_idx in enumerate(idxs):
                    sm_a, sm_b, T_a_raw, T_b_raw, M_raw = records[orig_idx]
                    Ta = sim3.validate(T_a_raw)
                    Tb = sim3.validate(T_b_raw)
                    M = sim3.validate(M_raw)
                    Ta_i = sim3.inverse(Ta)
                    Tb_i = sim3.inverse(Tb)
                    M_i = sim3.inverse(M)
                    Ta_inv[k] = Ta_i
                    H[k] = Ta @ M @ Tb_i
                    B_right[k] = Tb @ M_i
                    pos_a[k] = Ta[:3, 3]
                    pos_b[k] = Tb[:3, 3]
                    if paths_a is not None and sm_a in paths_a:
                        has_pa[k] = True
                        pa_val[k] = float(paths_a[sm_a])
                    if paths_b is not None and sm_b in paths_b:
                        has_pb[k] = True
                        pb_val[k] = float(paths_b[sm_b])

                max_t = float(max_translation_m)
                max_r = float(max_rotation_deg)
                max_s = float(max_log_scale)
                dm = float(drift_m_per_m)
                dr = float(drift_deg_per_m)
                max_er = float(max_extra_rotation_deg)

                for i in range(m - 1):
                    cycles = (Ta_inv[i] @ H[i + 1:]) @ B_right[i]
                    s = np.linalg.norm(cycles[:, :3, 0], axis=1)
                    s_safe = np.maximum(s, 1e-12)
                    scale_err = np.abs(np.log(s_safe))
                    R = cycles[:, :3, :3] / s_safe[:, None, None]
                    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
                    rot_err_deg = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
                    trans_err = np.linalg.norm(cycles[:, :3, 3], axis=1)

                    pos_arc_a = np.linalg.norm(pos_a[i + 1:] - pos_a[i], axis=1)
                    pos_arc_b = np.linalg.norm(pos_b[i + 1:] - pos_b[i], axis=1)
                    arc_a = np.where(has_pa[i] & has_pa[i + 1:], np.abs(pa_val[i + 1:] - pa_val[i]), pos_arc_a)
                    arc_b = np.where(has_pb[i] & has_pb[i + 1:], np.abs(pb_val[i + 1:] - pb_val[i]), pos_arc_b)
                    arc = arc_a + arc_b

                    ok = (
                        (trans_err <= (max_t + dm * arc))
                        & (rot_err_deg <= (max_r + np.minimum(max_er, dr * arc)))
                        & (scale_err <= max_s)
                    )
                    total_checks += int(len(ok))
                    passed_checks += int(np.sum(ok))
                    trans_vals.extend(trans_err.tolist())
                    rot_vals.extend(rot_err_deg.tolist())
                    scale_vals.extend(scale_err.tolist())
                    adj[i, i + 1:] = ok
                    adj[i + 1:, i] = ok
            else:
                for i in range(m - 1):
                    rec1 = canon_recs[idxs[i]]
                    for j in range(i + 1, m):
                        rec2 = canon_recs[idxs[j]]
                        res = evaluate_pair_consistency(
                            rec1,
                            rec2,
                            pcm_mode='uncertainty',
                            paths_by_agent=paths_by_agent,
                            odom_edges_by_agent=odom_edges_by_agent,
                            cfg=u_cfg,
                        )
                        total_checks += 1
                        ok = bool(res['consistent'])
                        if ok:
                            passed_checks += 1
                        elif res['reason'] == 'abs_cap':
                            rej_abs_cap += 1
                        elif res['reason'] == 'mahalanobis':
                            rej_mahalanobis += 1
                        else:
                            rej_invalid += 1
                        for src in res.get('cov_sources', ()):
                            cov_src_counts[src] = cov_src_counts.get(src, 0) + 1
                        if res['d2'] is not None:
                            d2_vals.append(float(res['d2']))
                        if np.isfinite(res['trans_err_m']):
                            trans_vals.append(float(res['trans_err_m']))
                        if np.isfinite(res['rot_err_deg']):
                            rot_vals.append(float(res['rot_err_deg']))
                        if np.isfinite(res['scale_err']):
                            scale_vals.append(float(res['scale_err']))
                        if len(debug_pairs) < debug_limit:
                            debug_pairs.append({
                                'pair': [f"{rec1['submap_a']}->{rec1['submap_b']}", f"{rec2['submap_a']}->{rec2['submap_b']}"],
                                'ok': ok,
                                'reason': res['reason'],
                                'd2': res['d2'],
                                'trans_err_m': res['trans_err_m'],
                                'rot_err_deg': res['rot_err_deg'],
                                'scale_err': res['scale_err'],
                            })
                        adj[i, j] = adj[j, i] = ok

        weights = [float(candidates[k].get('confidence', 0.0)) for k in idxs]
        best, hit_limit, steps = _find_best_clique_with_stats(adj, weights)
        clique_hit_limit = clique_hit_limit or hit_limit
        clique_steps_total += steps
        if not best or len(best) < int(min_clique_size):
            for idx in idxs:
                rejected[idx] = 'pcm_below_min_clique'
            continue

        kept_local = set(best)
        for local_i, idx in enumerate(idxs):
            if local_i in kept_local:
                accepted.add(idx)
            else:
                rejected[idx] = 'pcm_inconsistent'

    total_cov = sum(cov_src_counts.values())
    proxy_cov = cov_src_counts.get('proxy', 0)
    stats = {
        'mode': pcm_mode,
        'chi2_threshold': float(u_cfg['pcm_u_chi2_threshold']) if pcm_mode == 'uncertainty' else None,
        'total_pair_checks': int(total_checks),
        'passed_checks': int(passed_checks),
        'rejected_abs_cap': int(rej_abs_cap),
        'rejected_mahalanobis': int(rej_mahalanobis),
        'rejected_invalid': int(rej_invalid),
        'cov_source_counts': cov_src_counts,
        'proxy_fraction': float(proxy_cov / total_cov) if total_cov > 0 else None,
        'd2_quantiles': _quantiles(d2_vals),
        'trans_err_quantiles_m': _quantiles(trans_vals),
        'rot_err_quantiles_deg': _quantiles(rot_vals),
        'scale_err_quantiles': _quantiles(scale_vals),
        'clique_hit_step_limit': bool(clique_hit_limit),
        'clique_steps': int(clique_steps_total),
    }
    if debug_pairs:
        stats['debug_pairs'] = debug_pairs
    if return_stats:
        return sorted(accepted), rejected, stats
    return sorted(accepted), rejected
