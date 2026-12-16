"""Cross-agent place recognition candidate retrieval using compact global descriptors."""
from __future__ import annotations

import numpy as np


def retrieve_candidates(
    agent_descriptors,
    top_k=5,
    min_similarity=0.25,
    initial_placements=None,
    poses_by_agent=None,
    max_prior_distance_m=None,
):
    """Find top cross-agent submap candidate pairs ordered deterministically by similarity.

    ``agent_descriptors`` maps ``agent_id -> {submap_id: feat_dict}``.
    """
    top_k = max(1, int(top_k))
    min_sim = float(min_similarity)
    agent_ids = sorted(agent_descriptors)
    candidates = []

    for idx_a in range(len(agent_ids)):
        agent_a = agent_ids[idx_a]
        submaps_a = sorted(agent_descriptors[agent_a])
        if not submaps_a:
            continue
        vecs_a = [np.asarray(agent_descriptors[agent_a][sid]['global_descriptor'], dtype=np.float32) for sid in submaps_a]
        nonempty_a = [v.shape for v in vecs_a if np.any(v != 0)]
        shape_a = nonempty_a[0] if nonempty_a else vecs_a[0].shape
        valid_a = [(submaps_a[i], v) for i, v in enumerate(vecs_a) if v.shape == shape_a]
        if not valid_a:
            continue
        valid_sids_a = [sid for sid, _ in valid_a]
        mat_a = np.stack([v for _, v in valid_a])

        for idx_b in range(idx_a + 1, len(agent_ids)):
            agent_b = agent_ids[idx_b]
            submaps_b = sorted(agent_descriptors[agent_b])
            if not submaps_b:
                continue
            vecs_b = [np.asarray(agent_descriptors[agent_b][sid]['global_descriptor'], dtype=np.float32) for sid in submaps_b]
            nonempty_b = [v.shape for v in vecs_b if np.any(v != 0)]
            shape_b = nonempty_b[0] if nonempty_b else vecs_b[0].shape
            if shape_a != shape_b:
                continue
            valid_b = [(submaps_b[j], v) for j, v in enumerate(vecs_b) if v.shape == shape_b]
            if not valid_b:
                continue
            valid_sids_b = [sid for sid, _ in valid_b]

            mat = mat_a @ np.stack([v for _, v in valid_b]).T
            prior_a = (initial_placements or {}).get(agent_a)
            prior_b = (initial_placements or {}).get(agent_b)
            use_prior_gate = (
                max_prior_distance_m is not None
                and prior_a is not None
                and prior_b is not None
                and poses_by_agent is not None
            )

            pair_candidates = []
            for i, sid_a in enumerate(valid_sids_a):
                row = mat[i]
                order = np.argsort(-row, kind='mergesort')
                kept_for_i = 0
                for j in order:
                    sim = float(row[j])
                    if sim < min_sim:
                        break
                    sid_b = valid_sids_b[int(j)]
                    if use_prior_gate:
                        pa = (prior_a @ poses_by_agent[agent_a][sid_a])[:3, 3]
                        pb = (prior_b @ poses_by_agent[agent_b][sid_b])[:3, 3]
                        if float(np.linalg.norm(pa - pb)) > float(max_prior_distance_m):
                            continue
                    pair_candidates.append({
                        'agent_a': agent_a,
                        'submap_a': sid_a,
                        'agent_b': agent_b,
                        'submap_b': sid_b,
                        'similarity': sim,
                    })
                    kept_for_i += 1
                    if kept_for_i >= top_k:
                        break
            candidates.extend(pair_candidates)

    candidates.sort(key=lambda c: (-c['similarity'], c['agent_a'], c['submap_a'], c['agent_b'], c['submap_b']))
    return candidates
