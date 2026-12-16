"""Automatic inter-agent place recognition, geometric verification, and PCM filtering."""
from __future__ import annotations

import numpy as np

from ..mapper import sim3
from ..mapper.matching import verify_pair
from .descriptors import load_or_extract_agent_descriptors
from .global_graph import global_id
from .pcm import loop_cycle_consistent, select_consistent_set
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
    paths_by_agent=None,
    descriptors=None,
):
    """Discover and verify consistent inter-agent Sim(3) visual constraints."""
    settings = dict(cfg or {})
    if descriptors is None:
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
                max_log_scale=float(settings.get('pcm_max_log_scale', 0.20)),
                paths_by_agent=paths_by_agent,
                drift_m_per_m=float(settings.get('pcm_drift_m_per_m', 0.025)),
                drift_deg_per_m=float(settings.get('pcm_drift_deg_per_m', 0.08)),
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


def _pair_key(rec):
    return (rec['agent_a'], rec['submap_a'], rec['agent_b'], rec['submap_b'])


def _global_pose_residual(T_Ga, T_Gb, T_source_target):
    expected = sim3.validate(T_source_target)
    delta = sim3.log(sim3.inverse(expected) @ (sim3.inverse(T_Ga) @ T_Gb))
    t_err = float(np.linalg.norm(delta[:3]))
    r_err_deg = float(np.degrees(np.linalg.norm(delta[3:6])))
    s_err = float(abs(delta[6]))
    return t_err, r_err_deg, s_err


def find_pose_guided_constraints(
    agents,
    global_poses_by_agent,
    local_poses_by_agent,
    paths_by_agent,
    descriptors,
    matcher,
    cfg,
    accepted_records,
    rejected_records,
    max_distance_m=5.0,
    max_angle_deg=55.0,
    top_k=3,
    max_translation_m=4.0,
    max_rotation_deg=25.0,
    max_log_scale=0.15,
    local_arc_m=40.0,
    min_local_support=2,
):
    """Reclaim PCM-rejected pairs and discover spatially close pairs using current global poses."""
    settings = dict(cfg or {})
    depth_tol = float(settings.get('loop_depth_relative_error', 0.2))
    bidir = bool(settings.get('inter_agent_bidirectional', True))

    accepted_pairs = {_pair_key(r) for r in accepted_records}
    tried_non_pcm_pairs = set()
    pcm_rejected_by_key = {}
    for rec in rejected_records:
        key = _pair_key(rec)
        if rec.get('reason') == 'pcm_inconsistent':
            pcm_rejected_by_key[key] = rec
        else:
            tried_non_pcm_pairs.add(key)

    stage2_candidates = []
    seen_stage2_keys = set()

    # 1. Re-evaluate previously PCM-rejected pairs using Stage-1 solved global poses.
    for key in sorted(pcm_rejected_by_key):
        if key in accepted_pairs:
            continue
        rec = pcm_rejected_by_key[key]
        a, sa, b, sb = key
        if a not in global_poses_by_agent or b not in global_poses_by_agent:
            continue
        if sa not in global_poses_by_agent[a] or sb not in global_poses_by_agent[b]:
            continue
        T_src_dst = rec.get('T_source_target')
        if T_src_dst is None:
            continue
        t_err, r_err, s_err = _global_pose_residual(
            global_poses_by_agent[a][sa],
            global_poses_by_agent[b][sb],
            T_src_dst,
        )
        if t_err <= max_translation_m and r_err <= max_rotation_deg and s_err <= max_log_scale:
            seen_stage2_keys.add(key)
            stage2_candidates.append((
                {
                    'agent_a': a,
                    'submap_a': sa,
                    'agent_b': b,
                    'submap_b': sb,
                    'similarity': float(rec.get('similarity', 0.0)),
                },
                True,
            ))

    # 2. Pose-guided bidirectional spatial nearest-neighbor retrieval.
    reg_agents = sorted(aid for aid in (ag.agent_id for ag in agents) if global_poses_by_agent.get(aid))
    cos_min = float(np.cos(np.radians(max_angle_deg)))
    top_k = max(1, int(top_k))
    spatial_pairs = []
    for idx_a in range(len(reg_agents)):
        agent_a = reg_agents[idx_a]
        submaps_a = sorted(global_poses_by_agent[agent_a])
        if not submaps_a:
            continue
        poses_a = [np.asarray(global_poses_by_agent[agent_a][sid], float) for sid in submaps_a]
        pos_a = np.array([T[:3, 3] for T in poses_a])
        z_a = np.array([T[:3, 2] / max(float(np.linalg.norm(T[:3, 2])), 1e-12) for T in poses_a])

        for idx_b in range(idx_a + 1, len(reg_agents)):
            agent_b = reg_agents[idx_b]
            submaps_b = sorted(global_poses_by_agent[agent_b])
            if not submaps_b:
                continue
            poses_b = [np.asarray(global_poses_by_agent[agent_b][sid], float) for sid in submaps_b]
            pos_b = np.array([T[:3, 3] for T in poses_b])
            z_b = np.array([T[:3, 2] / max(float(np.linalg.norm(T[:3, 2])), 1e-12) for T in poses_b])

            dist = np.linalg.norm(pos_a[:, None, :] - pos_b[None, :, :], axis=2)
            valid = (dist <= float(max_distance_m)) & ((z_a @ z_b.T) >= cos_min)

            picked = set()
            for i in range(len(submaps_a)):
                cols = np.flatnonzero(valid[i])
                if len(cols):
                    best_cols = cols[np.argsort(dist[i, cols], kind='mergesort')[:top_k]]
                    for j in best_cols:
                        picked.add((i, int(j)))
            for j in range(len(submaps_b)):
                rows = np.flatnonzero(valid[:, j])
                if len(rows):
                    best_rows = rows[np.argsort(dist[rows, j], kind='mergesort')[:top_k]]
                    for i in best_rows:
                        picked.add((int(i), j))

            for i, j in sorted(picked):
                sa, sb = submaps_a[i], submaps_b[j]
                key = (agent_a, sa, agent_b, sb)
                if key in accepted_pairs or key in tried_non_pcm_pairs or key in seen_stage2_keys:
                    continue
                if sa not in descriptors.get(agent_a, {}) or sb not in descriptors.get(agent_b, {}):
                    continue
                seen_stage2_keys.add(key)
                desc_a = descriptors[agent_a][sa]['global_descriptor']
                desc_b = descriptors[agent_b][sb]['global_descriptor']
                sim = float(np.dot(desc_a, desc_b)) if desc_a.shape == desc_b.shape else 0.0
                spatial_pairs.append((float(dist[i, j]), {
                    'agent_a': agent_a,
                    'submap_a': sa,
                    'agent_b': agent_b,
                    'submap_b': sb,
                    'similarity': sim,
                }))

    for _, cand in sorted(spatial_pairs, key=lambda item: (item[0], item[1]['agent_a'], item[1]['submap_a'], item[1]['agent_b'], item[1]['submap_b'])):
        stage2_candidates.append((cand, False))

    # 3. Verify Stage-2 candidates and filter by coarse global sanity gate.
    newly_rejected = []
    verified_stage2 = []
    for cand, is_reclaimed in stage2_candidates:
        feat_a = descriptors[cand['agent_a']][cand['submap_a']]
        feat_b = descriptors[cand['agent_b']][cand['submap_b']]
        res = verify_pair(
            feat_a,
            feat_b,
            matcher,
            settings,
            depth_tolerance=depth_tol,
            bidirectional=bidir,
        )
        if not res['accepted']:
            if not is_reclaimed:
                newly_rejected.append(_constraint_record(cand, res, status='rejected', reason=res['reason'], include_points=False))
            continue

        T_src_dst = np.eye(4)
        T_src_dst[:3, :3] = (1.0 / float(res['scale'])) * res['T_a_b'][:3, :3]
        T_src_dst[:3, 3] = res['T_a_b'][:3, 3]
        t_err, r_err, s_err = _global_pose_residual(
            global_poses_by_agent[cand['agent_a']][cand['submap_a']],
            global_poses_by_agent[cand['agent_b']][cand['submap_b']],
            T_src_dst,
        )
        if t_err > max_translation_m or r_err > max_rotation_deg or s_err > max_log_scale:
            if not is_reclaimed:
                newly_rejected.append(_constraint_record(cand, res, status='rejected', reason='stage2_global_mismatch', include_points=False))
            continue

        verified_stage2.append((cand, res, T_src_dst, t_err, r_err, s_err, is_reclaimed))

    # 4. Local-neighborhood loop-cycle PCM per agent pair.
    newly_accepted = []
    reclaimed_pairs = set()
    if verified_stage2:
        stage1_by_pair = {}
        for rec in accepted_records:
            pair = (rec['agent_a'], rec['agent_b'])
            stage1_by_pair.setdefault(pair, []).append(rec)

        stage2_by_pair = {}
        for item in verified_stage2:
            cand = item[0]
            pair = (cand['agent_a'], cand['agent_b'])
            stage2_by_pair.setdefault(pair, []).append(item)

        def _path(aid, sid):
            return float((paths_by_agent or {}).get(aid, {}).get(sid, 0.0))

        for pair in sorted(stage2_by_pair):
            a, b = pair
            pool_entries = []
            for rec in stage1_by_pair.get(pair, []):
                pool_entries.append((
                    rec['submap_a'],
                    rec['submap_b'],
                    np.asarray(rec['T_source_target'], float),
                    _path(a, rec['submap_a']),
                    _path(b, rec['submap_b']),
                ))
            s2_offset = len(pool_entries)
            for item in stage2_by_pair[pair]:
                cand, res, T_src_dst, *_ = item
                pool_entries.append((
                    cand['submap_a'],
                    cand['submap_b'],
                    T_src_dst,
                    _path(a, cand['submap_a']),
                    _path(b, cand['submap_b']),
                ))

            m = len(pool_entries)
            for idx_local, item in enumerate(stage2_by_pair[pair]):
                cand, res, T_src_dst, t_err, r_err, s_err, is_reclaimed = item
                p_idx = s2_offset + idx_local
                sa, sb, M1, pa1, pb1 = pool_entries[p_idx]
                Ta1 = local_poses_by_agent[a][sa]
                Tb1 = local_poses_by_agent[b][sb]
                consistent_neighbors = 0
                for q_idx in range(m):
                    if q_idx == p_idx:
                        continue
                    qa, qb, M2, pa2, pb2 = pool_entries[q_idx]
                    arc = abs(pa1 - pa2) + abs(pb1 - pb2)
                    if arc > float(local_arc_m):
                        continue
                    if loop_cycle_consistent(
                        Ta1,
                        local_poses_by_agent[a][qa],
                        Tb1,
                        local_poses_by_agent[b][qb],
                        M1,
                        M2,
                        arc_m=arc,
                        max_translation_m=float(settings.get('pcm_max_translation_m', 0.5)),
                        max_rotation_deg=float(settings.get('pcm_max_rotation_deg', 15.0)),
                        max_log_scale=float(settings.get('stage2_pcm_max_log_scale', 0.14)),
                        drift_m_per_m=float(settings.get('stage2_pcm_drift_m_per_m', 0.03)),
                        drift_deg_per_m=float(settings.get('stage2_pcm_drift_deg_per_m', 0.10)),
                    ):
                        consistent_neighbors += 1

                tight_global = t_err <= 1.0 and r_err <= 10.0 and s_err <= min(float(max_log_scale), 0.12)
                accept_s2 = consistent_neighbors >= int(min_local_support) or (
                    tight_global and (consistent_neighbors >= 1 or int(res['inliers']) >= 100)
                )
                if accept_s2:
                    newly_accepted.append(_constraint_record(cand, res, status='accepted', include_points=True))
                    if is_reclaimed:
                        reclaimed_pairs.add(_pair_key(cand))
                elif not is_reclaimed:
                    newly_rejected.append(
                        _constraint_record(cand, res, status='rejected', reason='stage2_local_inconsistent', include_points=False)
                    )

    return {
        'candidates': len(stage2_candidates),
        'accepted': newly_accepted,
        'rejected': newly_rejected,
        'reclaimed_pairs': reclaimed_pairs,
    }
