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


def _maximum_cliques(adj):
    """Bron-Kerbosch maximum clique finder on small boolean adjacency matrix ``adj``."""
    n = len(adj)
    if n == 0:
        return []
    neighbours = [set(np.flatnonzero(adj[i]).tolist()) for i in range(n)]
    cliques = []

    def expand(R, P, X):
        if not P and not X:
            cliques.append(tuple(sorted(R)))
            return
        union_px = P | X
        pivot = max(union_px, key=lambda u: len(P & neighbours[u]))
        for v in sorted(P - neighbours[pivot]):
            expand(R | {v}, P & neighbours[v], X & neighbours[v])
            P = P - {v}
            X = X | {v}

    expand(set(), set(range(n)), set())
    return cliques


def _canonical_candidate(cand, poses_by_agent):
    agent_a, submap_a = cand['agent_a'], cand['submap_a']
    agent_b, submap_b = cand['agent_b'], cand['submap_b']
    T_uk_vk = np.asarray(cand['T_a_b'], float)
    scale_ratio = float(cand['scale'])
    if agent_a > agent_b:
        agent_a, agent_b = agent_b, agent_a
        submap_a, submap_b = submap_b, submap_a
        M = np.eye(4)
        M[:3, :3] = (1.0 / scale_ratio) * T_uk_vk[:3, :3]
        M[:3, 3] = T_uk_vk[:3, 3]
        M_inv = sim3.inverse(M)
        scale_ratio = 1.0 / scale_ratio
        T_uk_vk = sim3.pose(M_inv)
        T_uk_vk[:3, 3] = M_inv[:3, 3]

    T_Aa_uk = poses_by_agent[agent_a][submap_a]
    T_Ab_vk = poses_by_agent[agent_b][submap_b]
    T_Aa_Ab = implied_agent_transform(T_Aa_uk, T_Ab_vk, T_uk_vk, scale_ratio)
    return (agent_a, agent_b), T_Aa_Ab


def select_consistent_set(
    candidates,
    poses_by_agent,
    min_clique_size=2,
    max_translation_m=0.5,
    max_rotation_deg=15.0,
    max_log_scale=0.15,
):
    """Filter candidate inter-agent constraints per agent pair via PCM maximum clique.

    Returns ``(accepted_indices, rejected_reasons)`` aligned with ``candidates``.
    """
    groups = {}
    transforms = {}
    for idx, cand in enumerate(candidates):
        pair_key, T_Aa_Ab = _canonical_candidate(cand, poses_by_agent)
        groups.setdefault(pair_key, []).append(idx)
        transforms[idx] = T_Aa_Ab

    accepted = set()
    rejected = {}

    for pair_key in sorted(groups):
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
        for i in range(m):
            for j in range(i + 1, m):
                if are_consistent(
                    transforms[idxs[i]],
                    transforms[idxs[j]],
                    max_translation_m=max_translation_m,
                    max_rotation_deg=max_rotation_deg,
                    max_log_scale=max_log_scale,
                ):
                    adj[i, j] = adj[j, i] = True

        cliques = _maximum_cliques(adj)
        if not cliques:
            for idx in idxs:
                rejected[idx] = 'pcm_below_min_clique'
            continue

        best = max(
            cliques,
            key=lambda c: (
                len(c),
                round(sum(float(candidates[idxs[k]].get('confidence', 0.0)) for k in c), 9),
                tuple(-k for k in c),
            ),
        )
        if len(best) < int(min_clique_size):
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
