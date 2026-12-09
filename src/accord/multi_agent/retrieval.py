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

        for idx_b in range(idx_a + 1, len(agent_ids)):
            agent_b = agent_ids[idx_b]
            submaps_b = sorted(agent_descriptors[agent_b])
            if not submaps_b:
                continue
            vecs_b = [np.asarray(agent_descriptors[agent_b][sid]['global_descriptor'], dtype=np.float32) for sid in submaps_b]
            if vecs_a[0].shape != vecs_b[0].shape:
                continue

            mat = np.stack(vecs_a) @ np.stack(vecs_b).T
            prior_a = (initial_placements or {}).get(agent_a)
            prior_b = (initial_placements or {}).get(agent_b)
            use_prior_gate = (
                max_prior_distance_m is not None
                and prior_a is not None
                and prior_b is not None
                and poses_by_agent is not None
            )

            pair_candidates = []
            for i, sid_a in enumerate(submaps_a):
                row = mat[i]
                order = np.argsort(-row, kind='mergesort')
                kept_for_i = 0
                for j in order:
                    sim = float(row[j])
                    if sim < min_sim:
                        break
                    sid_b = submaps_b[int(j)]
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
