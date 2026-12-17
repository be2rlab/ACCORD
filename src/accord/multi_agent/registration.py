"""Automatic inter-agent place recognition, geometric verification, and PCM filtering."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from ..mapper import sim3
from ..mapper.matching import DEFAULT_MATCHING_CFG, verify_pair
from .descriptors import load_or_extract_agent_descriptors
from .global_graph import global_id
from .pcm import evaluate_pair_consistency, loop_cycle_consistent, match_covariance, select_consistent_set
from .retrieval import retrieve_candidates


def _kit_digest(kit: dict) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    shape = tuple(int(x) for x in kit['shape'])
    h.update(repr(shape).encode('ascii'))
    h.update(np.ascontiguousarray(kit['pixels'], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(kit['depth'], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(kit['K'], dtype=np.float64).tobytes())
    desc = kit.get('descriptors')
    if desc is not None:
        h.update(b'\x01')
        h.update(np.ascontiguousarray(desc, dtype=np.float32).tobytes())
    else:
        h.update(b'\x00')
    return h.digest()


def _copy_verify_result(res: dict) -> dict:
    out = {}
    for k, v in res.items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    return out


class VerifyCache:
    """Per-case deterministic cache for ``verify_pair`` outputs keyed by inputs, config, and pair seed."""

    def __init__(self):
        self._cache: dict[tuple, dict] = {}
        self.hits = 0
        self.misses = 0

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> dict | None:
        val = self._cache.get(key)
        if val is None:
            return None
        self.hits += 1
        return _copy_verify_result(val)

    def put(self, key: tuple, res: dict) -> None:
        self.misses += 1
        self._cache[key] = _copy_verify_result(res)


def _pair_rng_seed(seed: int, cand: dict) -> int:
    payload = f"{int(seed)}|{cand['agent_a']}|{cand['submap_a']}|{cand['agent_b']}|{cand['submap_b']}".encode('utf-8')
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), 'little') & 0x7FFFFFFF


def _verify_pair_cached(
    cand: dict,
    feat_a: dict,
    feat_b: dict,
    matcher,
    settings: dict,
    depth_tolerance: float,
    bidirectional: bool,
    seed: int | None = None,
    verify_cache: VerifyCache | None = None,
) -> dict:
    pair_seed = _pair_rng_seed(int(seed), cand) if seed is not None else None
    key = None
    if verify_cache is not None:
        cfg_sig = (
            int(settings.get('loop_min_matches', DEFAULT_MATCHING_CFG['loop_min_matches'])),
            int(settings.get('loop_min_inliers', DEFAULT_MATCHING_CFG['loop_min_inliers'])),
            float(settings.get('loop_min_inlier_ratio', DEFAULT_MATCHING_CFG['loop_min_inlier_ratio'])),
            float(settings.get('loop_reprojection_px', DEFAULT_MATCHING_CFG['loop_reprojection_px'])),
            float(depth_tolerance),
            int(settings.get('sparse_max_points', DEFAULT_MATCHING_CFG['sparse_max_points'])),
            bool(bidirectional),
            float(settings.get('bidirectional_max_translation_m', 0.5)),
            float(settings.get('bidirectional_max_rotation_deg', 15.0)),
            float(settings.get('bidirectional_max_log_scale', 0.2)),
            pair_seed,
        )
        key = (_kit_digest(feat_a), _kit_digest(feat_b), cfg_sig)
        cached = verify_cache.get(key)
        if cached is not None:
            return cached

    if pair_seed is not None:
        cv2.setRNGSeed(pair_seed)
    res = verify_pair(
        feat_a,
        feat_b,
        matcher,
        settings,
        depth_tolerance=depth_tolerance,
        bidirectional=bidirectional,
    )
    if verify_cache is not None and key is not None:
        verify_cache.put(key, res)
    return res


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
        'depth_log_spread': (verified or {}).get('depth_log_spread'),
        'depth_median_m': (verified or {}).get('depth_median_m'),
        'baseline_m': (verified or {}).get('baseline_m'),
        'focal_px': (verified or {}).get('focal_px'),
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
    odom_edges_by_agent=None,
    seed=None,
    verify_cache=None,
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
        res = _verify_pair_cached(
            cand,
            feat_a,
            feat_b,
            matcher,
            settings,
            depth_tolerance=settings.get('loop_depth_relative_error', 0.2),
            bidirectional=bool(settings.get('inter_agent_bidirectional', True)),
            seed=seed,
            verify_cache=verify_cache,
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
            'inliers': res.get('inliers'),
            'reprojection_rmse_px': res.get('reprojection_rmse_px'),
            'depth_error_relative': res.get('depth_error_relative'),
            'depth_log_spread': res.get('depth_log_spread'),
            'depth_median_m': res.get('depth_median_m'),
            'baseline_m': res.get('baseline_m'),
            'focal_px': res.get('focal_px'),
            'covariance': res.get('covariance'),
        }
        for cand, res in verified_entries
    ]

    # Group by pair so hybrid mode can allow min_clique_size=1 if both agents have priors,
    # while unprioritized pairs strictly require >= pcm_min_consistent_loops (default 2).
    pcm_mode = str(settings.get('pcm_mode', 'drift'))
    pcm_stats_list = []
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
            acc_sub, rej_sub, sub_stats = select_consistent_set(
                sub_inputs,
                local_poses_by_agent,
                min_clique_size=min_clique,
                max_translation_m=float(settings.get('pcm_max_translation_m', 0.5)),
                max_rotation_deg=float(settings.get('pcm_max_rotation_deg', 15.0)),
                max_log_scale=float(settings.get('pcm_max_log_scale', 0.20)),
                paths_by_agent=paths_by_agent,
                drift_m_per_m=float(settings.get('pcm_drift_m_per_m', 0.025)),
                drift_deg_per_m=float(settings.get('pcm_drift_deg_per_m', 0.08)),
                pcm_mode=pcm_mode,
                odom_edges_by_agent=odom_edges_by_agent,
                cfg=settings,
                return_stats=True,
            )
            pcm_stats_list.append(sub_stats)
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

    pcm_summary = {
        'mode': pcm_mode,
        'chi2_threshold': next((s.get('chi2_threshold') for s in pcm_stats_list if s.get('chi2_threshold') is not None), None),
        'total_pair_checks': sum(s.get('total_pair_checks', 0) for s in pcm_stats_list),
        'passed_checks': sum(s.get('passed_checks', 0) for s in pcm_stats_list),
        'rejected_abs_cap': sum(s.get('rejected_abs_cap', 0) for s in pcm_stats_list),
        'rejected_mahalanobis': sum(s.get('rejected_mahalanobis', 0) for s in pcm_stats_list),
        'rejected_invalid': sum(s.get('rejected_invalid', 0) for s in pcm_stats_list),
        'proxy_fraction': (
            sum((s.get('cov_source_counts') or {}).get('proxy', 0) for s in pcm_stats_list)
            / max(sum(sum((s.get('cov_source_counts') or {}).values()) for s in pcm_stats_list), 1)
            if any(s.get('cov_source_counts') for s in pcm_stats_list)
            else None
        ),
        'd2_quantiles': next((s.get('d2_quantiles') for s in pcm_stats_list if s.get('d2_quantiles')), None),
        'clique_hit_step_limit': any(s.get('clique_hit_step_limit', False) for s in pcm_stats_list),
        'clique_steps': sum(s.get('clique_steps', 0) for s in pcm_stats_list),
    }

    return {
        'candidates': len(candidates),
        'accepted': accepted_records,
        'rejected': rejected_records,
        'deferred': [],
        'pcm_stats': pcm_summary,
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
    odom_edges_by_agent=None,
    seed=None,
    verify_cache=None,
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
        res = _verify_pair_cached(
            cand,
            feat_a,
            feat_b,
            matcher,
            settings,
            depth_tolerance=depth_tol,
            bidirectional=bidir,
            seed=seed,
            verify_cache=verify_cache,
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
    pcm_mode = str(settings.get('pcm_mode', 'drift'))
    s2_drift_m = 0.0 if pcm_mode == 'fixed' else float(settings.get('stage2_pcm_drift_m_per_m', 0.03))
    s2_drift_deg = 0.0 if pcm_mode == 'fixed' else float(settings.get('stage2_pcm_drift_deg_per_m', 0.10))
    newly_accepted = []
    reclaimed_pairs = set()
    discovered_accepted = 0
    reclaimed_accepted = 0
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
                M_rec = np.asarray(rec['T_source_target'], float)
                Sig_rec, src_rec = match_covariance(rec, cfg=settings)
                pool_entries.append({
                    'agent_a': a,
                    'agent_b': b,
                    'submap_a': rec['submap_a'],
                    'submap_b': rec['submap_b'],
                    'Ta': sim3.validate(local_poses_by_agent[a][rec['submap_a']]),
                    'Tb': sim3.validate(local_poses_by_agent[b][rec['submap_b']]),
                    'M': sim3.validate(M_rec),
                    'Sigma_m': Sig_rec,
                    'cov_source': src_rec,
                    'pa': _path(a, rec['submap_a']),
                    'pb': _path(b, rec['submap_b']),
                })
            s2_offset = len(pool_entries)
            for item in stage2_by_pair[pair]:
                cand, res, T_src_dst, *_ = item
                cand_diag = dict(res, agent_a=a, agent_b=b, submap_a=cand['submap_a'], submap_b=cand['submap_b'])
                Sig_s2, src_s2 = match_covariance(cand_diag, cfg=settings)
                pool_entries.append({
                    'agent_a': a,
                    'agent_b': b,
                    'submap_a': cand['submap_a'],
                    'submap_b': cand['submap_b'],
                    'Ta': sim3.validate(local_poses_by_agent[a][cand['submap_a']]),
                    'Tb': sim3.validate(local_poses_by_agent[b][cand['submap_b']]),
                    'M': sim3.validate(T_src_dst),
                    'Sigma_m': Sig_s2,
                    'cov_source': src_s2,
                    'pa': _path(a, cand['submap_a']),
                    'pb': _path(b, cand['submap_b']),
                })

            m = len(pool_entries)
            s2_chi2 = float(settings.get('stage2_pcm_u_chi2_threshold', settings.get('pcm_u_chi2_threshold', 18.475)))
            for idx_local, item in enumerate(stage2_by_pair[pair]):
                cand, res, T_src_dst, t_err, r_err, s_err, is_reclaimed = item
                p_idx = s2_offset + idx_local
                rec1 = pool_entries[p_idx]
                consistent_neighbors = 0
                if pcm_mode == 'off':
                    consistent_neighbors = int(min_local_support)
                else:
                    for q_idx in range(m):
                        if q_idx == p_idx:
                            continue
                        rec2 = pool_entries[q_idx]
                        arc = abs(rec1['pa'] - rec2['pa']) + abs(rec1['pb'] - rec2['pb'])
                        if arc > float(local_arc_m):
                            continue
                        ev = evaluate_pair_consistency(
                            rec1,
                            rec2,
                            pcm_mode=pcm_mode,
                            paths_by_agent=paths_by_agent,
                            odom_edges_by_agent=odom_edges_by_agent,
                            cfg=settings,
                            max_translation_m=float(settings.get('pcm_max_translation_m', 0.5)),
                            max_rotation_deg=float(settings.get('pcm_max_rotation_deg', 15.0)),
                            max_log_scale=float(settings.get('stage2_pcm_max_log_scale', 0.14)),
                            drift_m_per_m=s2_drift_m,
                            drift_deg_per_m=s2_drift_deg,
                            chi2_threshold=s2_chi2,
                        )
                        if ev['consistent']:
                            consistent_neighbors += 1
                            if consistent_neighbors >= int(min_local_support):
                                break

                tight_global = t_err <= 1.0 and r_err <= 10.0 and s_err <= min(float(max_log_scale), 0.12)
                accept_s2 = consistent_neighbors >= int(min_local_support) or (
                    tight_global and (consistent_neighbors >= 1 or int(res['inliers']) >= 100)
                )
                if accept_s2:
                    newly_accepted.append(_constraint_record(cand, res, status='accepted', include_points=True))
                    if is_reclaimed:
                        reclaimed_pairs.add(_pair_key(cand))
                        reclaimed_accepted += 1
                    else:
                        discovered_accepted += 1
                elif not is_reclaimed:
                    newly_rejected.append(
                        _constraint_record(cand, res, status='rejected', reason='stage2_local_inconsistent', include_points=False)
                    )

    return {
        'candidates': len(stage2_candidates),
        'accepted': newly_accepted,
        'rejected': newly_rejected,
        'reclaimed_pairs': reclaimed_pairs,
        'reclaimed_accepted': int(reclaimed_accepted),
        'discovered_accepted': int(discovered_accepted),
    }
