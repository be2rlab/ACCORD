"""Automatic inter-agent place recognition, geometric verification, and PCM filtering."""
from __future__ import annotations

import numpy as np

from ..mapper import sim3
from ..mapper.matching import verify_pair
from .descriptors import load_or_extract_agent_descriptors
from .global_graph import global_id
from .pcm import select_consistent_set
from .retrieval import retrieve_candidates


def _constraint_record(cand, verified, status, reason=None, include_points=True):
    T_a_b = verified['T_a_b'] if verified and 'T_a_b' in verified else None
    scale = float(verified['scale']) if verified and 'scale' in verified else None
    sim3_matrix = None
    if T_a_b is not None and scale is not None:
        sim3_matrix = np.eye(4)
        sim3_matrix[:3, :3] = (1.0 / scale) * T_a_b[:3, :3]
        sim3_matrix[:3, 3] = T_a_b[:3, 3]

    record = {
        'source': global_id(cand['agent_a'], cand['submap_a']),
        'target': global_id(cand['agent_b'], cand['submap_b']),
        'agent_a': cand['agent_a'],
        'submap_a': cand['submap_a'],
        'agent_b': cand['agent_b'],
        'submap_b': cand['submap_b'],
        'type': 'sim3',
        'status': status,
        'reason': reason,
        'similarity': float(cand['similarity']),
        'T_source_target': sim3_matrix.tolist() if sim3_matrix is not None else None,
        'T_a_b': T_a_b.tolist() if T_a_b is not None else None,
        'scale': scale,
        'inliers': int((verified or {}).get('inliers', 0)),
        'inlier_ratio': float((verified or {}).get('inlier_ratio', 0.0)),
        'reprojection_rmse_px': (verified or {}).get('reprojection_rmse_px'),
        'depth_error_relative': (verified or {}).get('depth_error_relative'),
        'confidence': float((verified or {}).get('confidence', 0.0)),
        'provenance': 'visual',
        'verifier_version': (verified or {}).get('verifier_version'),
    }
    if include_points and verified and verified.get('accepted'):
        record['points_a'] = verified['points_a']
        record['points_b'] = verified['points_b']
    return record


def find_inter_agent_constraints(
    agents,
    local_poses_by_agent,
    matcher,
    cfg,
    initial_placements=None,
    mode='hybrid',
    cache_dir=None,
):
    """Discover and verify consistent inter-agent Sim(3) visual constraints."""
    settings = dict(cfg or {})
    descriptors = {
        agent.agent_id: load_or_extract_agent_descriptors(
            agent.artifact, agent.agent_id, matcher, settings, cache_dir=cache_dir
        )
        for agent in agents
    }

    placements = initial_placements if mode == 'hybrid' else None
    max_dist = settings.get('inter_agent_max_prior_distance_m') if placements else None
    candidates = retrieve_candidates(
        descriptors,
        top_k=settings.get('vpr_top_k', 5),
        min_similarity=settings.get('vpr_min_similarity', 0.25),
        initial_placements=placements,
        poses_by_agent=local_poses_by_agent,
        max_prior_distance_m=max_dist,
    )

    verified_entries = []
    rejected_records = []
    for cand in candidates:
        feat_a = descriptors[cand['agent_a']][cand['submap_a']]
        feat_b = descriptors[cand['agent_b']][cand['submap_b']]
        res = verify_pair(
            feat_a,
            feat_b,
            matcher,
            settings,
            depth_tolerance=settings.get('loop_depth_relative_error', 0.2),
            bidirectional=bool(settings.get('inter_agent_bidirectional', True)),
        )
        if not res['accepted']:
            rejected_records.append(_constraint_record(cand, res, status='rejected', reason=res['reason'], include_points=False))
            continue
        verified_entries.append((cand, res))

    pcm_inputs = [
        {
            'agent_a': cand['agent_a'],
            'submap_a': cand['submap_a'],
            'agent_b': cand['agent_b'],
            'submap_b': cand['submap_b'],
            'T_a_b': res['T_a_b'],
            'scale': res['scale'],
            'confidence': res['confidence'],
        }
        for cand, res in verified_entries
    ]

    # Group by pair so hybrid mode can allow min_clique_size=1 if both agents have priors,
    # while unprioritized pairs strictly require >= pcm_min_consistent_loops (default 2).
    default_min_clique = int(settings.get('pcm_min_consistent_loops', 2))
    accepted_records = []
    if pcm_inputs:
        by_pair = {}
        for idx, item in enumerate(pcm_inputs):
            key = tuple(sorted((item['agent_a'], item['agent_b'])))
            by_pair.setdefault(key, []).append(idx)

        for key in sorted(by_pair):
            pair_indices = by_pair[key]
            both_have_prior = bool(
                placements and key[0] in placements and key[1] in placements
            )
            min_clique = 1 if both_have_prior else default_min_clique
            sub_inputs = [pcm_inputs[i] for i in pair_indices]
            acc_sub, rej_sub = select_consistent_set(
                sub_inputs,
                local_poses_by_agent,
                min_clique_size=min_clique,
                max_translation_m=float(settings.get('pcm_max_translation_m', 0.5)),
                max_rotation_deg=float(settings.get('pcm_max_rotation_deg', 15.0)),
                max_log_scale=float(settings.get('pcm_max_log_scale', 0.15)),
            )
            acc_set = set(acc_sub)
            for local_pos, orig_idx in enumerate(pair_indices):
                cand, res = verified_entries[orig_idx]
                if local_pos in acc_set:
                    accepted_records.append(_constraint_record(cand, res, status='accepted', include_points=True))
                else:
                    rejected_records.append(
                        _constraint_record(
                            cand,
                            res,
                            status='rejected',
                            reason=rej_sub.get(local_pos, 'pcm_inconsistent'),
                            include_points=False,
                        )
                    )

    return {
        'candidates': len(candidates),
        'accepted': accepted_records,
        'rejected': rejected_records,
        'deferred': [],
    }
