"""Pairwise Consistent Measurement Set Maximization (PCM) for inter-agent Sim(3) outlier rejection."""
from __future__ import annotations

import numpy as np

from ..mapper import sim3


def implied_agent_transform(T_Aa_uk, T_Ab_vk, T_uk_vk, scale_ratio):
    """Compute the implied inter-agent Sim(3) transform ``T_Aa_Ab`` from one verified submap pair."""
    M_uk_vk = np.eye(4)
    M_uk_vk[:3, :3] = (1.0 / float(scale_ratio)) * np.asarray(T_uk_vk, float)[:3, :3]
    M_uk_vk[:3, 3] = np.asarray(T_uk_vk, float)[:3, 3]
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


def _find_best_clique(adj, weights, max_steps=200_000):
    """Tomita-style branch-and-bound maximum clique solver maximizing (size, weight, -ids)."""
    n = len(adj)
    if n == 0:
        return ()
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
    return best


def _canonical_candidate(cand, poses_by_agent):
    agent_a, submap_a = cand['agent_a'], cand['submap_a']
    agent_b, submap_b = cand['agent_b'], cand['submap_b']
    T_uk_vk = np.asarray(cand['T_a_b'], float)
    scale_ratio = float(cand['scale'])
    M_uk_vk = np.eye(4)
    M_uk_vk[:3, :3] = (1.0 / scale_ratio) * T_uk_vk[:3, :3]
    M_uk_vk[:3, 3] = T_uk_vk[:3, 3]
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
):
    """Filter candidate inter-agent constraints per agent pair via loop-cycle PCM maximum clique.

    Returns ``(accepted_indices, rejected_reasons)`` aligned with ``candidates``.
    """
    groups = {}
    records = {}
    for idx, cand in enumerate(candidates):
        pair_key, rec = _canonical_candidate(cand, poses_by_agent)
        groups.setdefault(pair_key, []).append(idx)
        records[idx] = rec

    accepted = set()
    rejected = {}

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
                adj[i, i + 1:] = ok
                adj[i + 1:, i] = ok

        weights = [float(candidates[k].get('confidence', 0.0)) for k in idxs]
        best = _find_best_clique(adj, weights)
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

    return sorted(accepted), rejected
