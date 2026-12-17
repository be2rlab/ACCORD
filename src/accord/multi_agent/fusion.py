"""Offline multi-agent session fusion."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np

from ..mapper import revisit, sim3
from ..mapper.features import Features
from ..mapper.fusion import fuse_map, owners, world_points
from .descriptors import load_or_extract_agent_descriptors
from .global_graph import GlobalGraph
from .joint_refinement import optimize_joint_pose_depth
from .registration import find_inter_agent_constraints, find_pose_guided_constraints
from .report import evaluate_quality_gates, write_session_outputs
from .session import SessionSpec, load_session

DEFAULT_REVISIT_CFG = {
    'depth_min_m': 0.15,
    'depth_max_m': 20.0,
    'depth_conf_quantile': 0.2,
    'revisit_step': 6,
    'revisit_max_angle_deg': 30.0,
    'revisit_gate_log': 0.5,
    'revisit_min_shared': 500,
    'revisit_prior_pairs': 1.0,
    'revisit_huber': 1.5,
}


class RevisitCache:
    """Cache ``revisit.Agreement`` corrections and rejected frame sets keyed by poses and revisit scope."""

    def __init__(self):
        self._cache: dict[tuple, tuple[dict, set, dict]] = {}
        self.hits = 0
        self.misses = 0

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(placed_submaps, global_nodes, pair_scope, shrink, revisit_cfg) -> tuple:
        cfg_keys = sorted(set(DEFAULT_REVISIT_CFG) | {'revisit_reject_log'})
        cfg_sig = tuple((k, str(revisit_cfg.get(k))) for k in cfg_keys)
        pose_sig = tuple(
            (
                sm['id'],
                sm.get('agent_id'),
                hashlib.blake2b(np.ascontiguousarray(global_nodes[sm['id']], dtype=np.float64).tobytes(), digest_size=16).digest(),
                hashlib.blake2b(np.ascontiguousarray(sm['poses'], dtype=np.float64).tobytes(), digest_size=16).digest(),
            )
            for sm in placed_submaps
        )
        return (str(pair_scope), int(shrink), cfg_sig, pose_sig)

    def get(self, key: tuple):
        val = self._cache.get(key)
        if val is None:
            return None
        self.hits += 1
        corr_map, rejected_frames, stats_base = val
        return (
            {k: (c.copy(), d.copy()) for k, (c, d) in corr_map.items()},
            set(rejected_frames),
            dict(stats_base),
        )

    def put(self, key: tuple, corr_map: dict, rejected_frames: set, stats_base: dict) -> None:
        self.misses += 1
        self._cache[key] = (
            {k: (c.copy(), d.copy()) for k, (c, d) in corr_map.items()},
            set(rejected_frames),
            dict(stats_base),
        )


class QualityGateError(RuntimeError):
    """Raised when multi-agent fusion completes with failed quality gates."""

    def __init__(self, report):
        self.report = report
        failures = '; '.join(report.get('quality_gate_failures') or ['unknown failure'])
        super().__init__(f'Multi-agent quality gates failed: {failures}')


def load_agent_run(agent):
    """Load an agent's read-only map index, run metadata, local graph (if any), and submaps."""
    run_meta = json.loads((agent.artifact / 'run.json').read_text(encoding='utf-8'))
    index = json.loads((agent.artifact / 'map' / 'map_index.json').read_text(encoding='utf-8'))
    graph_path = agent.artifact / 'map' / 'graph.json'
    local_graph = json.loads(graph_path.read_text(encoding='utf-8')) if graph_path.is_file() else None
    submaps = []
    local_poses = {}
    for submap_id in sorted(index.get('submaps') or {}):
        entry = index['submaps'][submap_id]
        npz_path = agent.artifact / 'map' / entry['file']
        with np.load(npz_path, allow_pickle=False) as archive:
            sm = {k: archive[k].copy() for k in archive.files}
        # Namespace both submap id and frame_ids so fusion.owners() never drops frames across agents.
        sm['id'] = f'{agent.agent_id}/{submap_id}'
        sm['agent_id'] = agent.agent_id
        sm['local_id'] = submap_id
        sm['frame_ids'] = [f'{agent.agent_id}/{fid}' for fid in entry['frame_ids']]
        submaps.append(sm)
        local_poses[submap_id] = np.asarray(entry['T_map_submap'], float)
    return dict(run_meta=run_meta, index=index, local_graph=local_graph, submaps=submaps, local_poses=local_poses)


def apply_agent_transform_to_submap(sm, T_G_submap, T_Ai_submap):
    """Place a copy of ``sm`` into global frame ``G`` without mutating the source array dict."""
    s_agent = sim3.scale(T_G_submap) / sim3.scale(T_Ai_submap)
    placed_sm = dict(sm)
    poses = np.asarray(sm['poses'], float).copy()
    poses[:, :3, 3] *= s_agent
    placed_sm['poses'] = poses
    return placed_sm, np.asarray(T_G_submap, float)


def _default_fusion_params(loaded_agents, voxel_m, pixel_step):
    mapping_cfgs = [((data['run_meta'].get('config') or {}).get('mapping') or {}) for data in loaded_agents.values()]
    resolved_voxel = voxel_m
    if resolved_voxel is None:
        resolved_voxel = next((float(c['voxel_m']) for c in mapping_cfgs if 'voxel_m' in c), 0.04)
    resolved_step = pixel_step
    if resolved_step is None:
        resolved_step = next((int(c['pixel_step']) for c in mapping_cfgs if 'pixel_step' in c), 4)
    return float(resolved_voxel), int(resolved_step)


def _count_agent_raw_points(placed_submaps, global_nodes, pixel_step, exclude_frames=None, max_depth_m=None):
    counts = {}
    for m, i in owners(placed_submaps):
        sm = placed_submaps[m]
        if exclude_frames and (sm['id'], i) in exclude_frames:
            continue
        xyz, _ = world_points(sm, i, global_nodes[sm['id']], pixel_step=pixel_step, max_depth_m=max_depth_m)
        valid = np.isfinite(xyz).all(axis=1)
        aid = sm['agent_id']
        counts[aid] = counts.get(aid, 0) + int(valid.sum())
    return counts


def _strip_constraint_points(records):
    return [{k: v for k, v in rec.items() if k not in ('points_a', 'points_b')} for rec in records]


def _seed_everything(seed):
    if seed is None:
        return
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    cv2.setRNGSeed(s)
    try:
        import sys
        if 'torch' in sys.modules:
            sys.modules['torch'].manual_seed(s)
            if sys.modules['torch'].cuda.is_available():
                sys.modules['torch'].cuda.manual_seed_all(s)
    except Exception:
        pass


def fuse_session(
    session_or_path,
    out_dir,
    mode='hybrid',
    revisit_correction=False,
    voxel_m=None,
    pixel_step=None,
    dof=5,
    gates=None,
    allow_legacy=True,
    strict=True,
    matcher=None,
    cfg=None,
    seed=None,
    descriptor_cache_dir=None,
    preloaded=None,
    verify_cache=None,
    revisit_cache=None,
):
    """Fuse a validated multi-agent session into ``out_dir`` without modifying source runs."""
    t_start_total = time.monotonic()
    if mode not in ('prior', 'auto', 'hybrid'):
        raise ValueError(f'unsupported fusion mode: {mode!r}')
    _seed_everything(seed)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'session output directory already exists and is non-empty: {out_dir}')

    v_hits_0 = int(verify_cache.hits) if verify_cache is not None else 0
    v_misses_0 = int(verify_cache.misses) if verify_cache is not None else 0
    r_hits_0 = int(revisit_cache.hits) if revisit_cache is not None else 0
    r_misses_0 = int(revisit_cache.misses) if revisit_cache is not None else 0

    t0 = time.monotonic()
    session = session_or_path if isinstance(session_or_path, SessionSpec) else load_session(session_or_path, allow_legacy=allow_legacy)
    preloaded_hit = preloaded is not None
    if preloaded is not None:
        loaded = {}
        for agent in session.agents:
            src_data = preloaded[agent.agent_id]
            loaded[agent.agent_id] = {
                'run_meta': src_data['run_meta'],
                'index': src_data['index'],
                'local_graph': src_data['local_graph'],
                'local_poses': src_data['local_poses'],
                'submaps': [dict(sm) for sm in src_data['submaps']],
            }
    else:
        loaded = {agent.agent_id: load_agent_run(agent) for agent in session.agents}
    resolved_voxel, resolved_step = _default_fusion_params(loaded, voxel_m, pixel_step)
    load_s = time.monotonic() - t0

    ref_id = session.reference_agent_id
    mapping_cfg = {
        'depth_min_m': 0.15,
        'depth_max_m': 20.0,
        'depth_conf_quantile': 0.2,
        **next((((data['run_meta'].get('config') or {}).get('mapping') or {}) for data in loaded.values()), {}),
        **(cfg or {}),
    }
    pcm_mode = str(mapping_cfg.get('pcm_mode', 'drift'))
    if pcm_mode not in ('off', 'fixed', 'drift', 'uncertainty'):
        raise ValueError(f'unsupported pcm_mode: {pcm_mode!r}')
    agent_transform_mode = str(mapping_cfg.get('agent_transform_mode', 'submap_sim3'))
    if agent_transform_mode not in ('submap_sim3', 'rigid_se3', 'rigid_sim3'):
        raise ValueError(f'unsupported agent_transform_mode: {agent_transform_mode!r}')
    revisit_scope = str(mapping_cfg.get('revisit_scope', 'all'))
    if revisit_scope not in ('all', 'intra_agent'):
        raise ValueError(f'unsupported revisit_scope: {revisit_scope!r}')
    enable_stage2 = bool(mapping_cfg.get('enable_pose_guided_stage2', True))
    enable_pruning = bool(mapping_cfg.get('enable_post_solve_pruning', True))
    joint_refinement = bool(mapping_cfg.get('joint_refinement', False))
    joint_lock_poses = bool(mapping_cfg.get('joint_lock_poses', False))
    if joint_refinement and int(dof) != 7:
        raise ValueError('joint_refinement MVP requires dof=7')
    if joint_refinement and revisit_correction:
        raise ValueError('revisit_correction and joint_refinement are mutually exclusive')

    graph = GlobalGraph(cfg=mapping_cfg)
    prior_agents = set()
    initial_placements_map = {}
    for agent in session.agents:
        aid = agent.agent_id
        placement = session.initial_placement.get(aid) if mode in ('prior', 'hybrid') else None
        if placement is not None:
            prior_agents.add(aid)
            initial_placements_map[aid] = placement.transform
        T_init = placement.transform if placement is not None else np.eye(4)
        graph.add_agent_run(
            aid,
            loaded[aid]['index'],
            local_graph=loaded[aid]['local_graph'],
            initial_T_G_Ai=T_init,
        )

    ref_nodes = graph.agent_nodes.get(ref_id) or []
    if not ref_nodes:
        raise ValueError(f'reference agent {ref_id!r} has no submaps for global gauge')
    ref_node = ref_nodes[0]
    if mode in ('prior', 'hybrid'):
        for agent in session.agents:
            aid = agent.agent_id
            if aid == ref_id:
                continue
            placement = session.initial_placement.get(aid)
            target_nodes = graph.agent_nodes.get(aid) or []
            if placement is not None and target_nodes:
                target_node = target_nodes[0]
                T_ref_target = sim3.inverse(graph.nodes[ref_node]['global_pose']) @ graph.nodes[target_node]['global_pose']
                graph.add_prior_placement(ref_node, target_node, T_ref_target)

    reg_result = {'candidates': 0, 'accepted': [], 'rejected': [], 'deferred': [], 'pcm_stats': None}
    descriptors_s = 0.0
    registration_s = 0.0
    desc_cache_hits = 0
    desc_cache_misses = 0
    if mode in ('auto', 'hybrid') and len(session.agents) > 1:
        active_matcher = matcher if matcher is not None else Features(mapping_cfg)
        local_poses = {aid: data['local_poses'] for aid, data in loaded.items()}
        paths_by_agent = {}
        for aid, gids in graph.agent_nodes.items():
            raw_paths = [float(graph.nodes[gid].get('path_m', 0.0)) for gid in gids]
            if any(p > 0.0 for p in raw_paths):
                paths_by_agent[aid] = {
                    graph.nodes[gid]['submap_id']: float(graph.nodes[gid].get('path_m', 0.0))
                    for gid in gids
                }
            else:
                cum = 0.0
                prev_t = None
                agent_paths = {}
                for gid in gids:
                    t_vec = np.asarray(graph.nodes[gid]['local_pose'], float)[:3, 3]
                    if prev_t is not None:
                        cum += float(np.linalg.norm(t_vec - prev_t))
                    prev_t = t_vec
                    agent_paths[graph.nodes[gid]['submap_id']] = cum
                paths_by_agent[aid] = agent_paths
        raw_cache_dir = descriptor_cache_dir or mapping_cfg.get('descriptor_cache_dir')
        cache_dir = Path(raw_cache_dir).resolve() if raw_cache_dir is not None else (out_dir / '.descriptor_cache')

        t_desc = time.monotonic()
        descriptors = {}
        for agent in session.agents:
            submap_ids = sorted(loaded[agent.agent_id]['index'].get('submaps') or {})
            for sid in submap_ids:
                if (agent.artifact / 'descriptors' / f'{sid}.npz').is_file() or (cache_dir / agent.agent_id / f'{sid}.npz').is_file():
                    desc_cache_hits += 1
                else:
                    desc_cache_misses += 1
            descriptors[agent.agent_id] = load_or_extract_agent_descriptors(
                agent.artifact, agent.agent_id, active_matcher, mapping_cfg, cache_dir=cache_dir
            )
        descriptors_s = time.monotonic() - t_desc

        odom_edges_by_agent = {}
        for aid, data in loaded.items():
            edge_map = {}
            for edge in ((data.get('local_graph') or {}).get('edges') or ()):
                if edge.get('kind') == 'odometry':
                    edge_map[(edge['a'], edge['b'])] = np.asarray(edge['sigmas'], float)
            odom_edges_by_agent[aid] = edge_map

        t_reg = time.monotonic()
        reg_result = find_inter_agent_constraints(
            session.agents,
            local_poses,
            active_matcher,
            mapping_cfg,
            initial_placements=initial_placements_map if mode == 'hybrid' else None,
            mode=mode,
            cache_dir=cache_dir,
            paths_by_agent=paths_by_agent,
            descriptors=descriptors,
            odom_edges_by_agent=odom_edges_by_agent,
            seed=seed,
            verify_cache=verify_cache,
        )
        registration_s = time.monotonic() - t_reg
        for constraint in reg_result['accepted']:
            graph.add_inter_agent_constraint(constraint)

    t_solve = time.monotonic()
    solve_result = graph.solve(
        ref_id,
        dof=dof,
        prior_agents=prior_agents,
        agent_transform_mode=agent_transform_mode,
    )
    graph_solve_s = time.monotonic() - t_solve

    stage2_s = 0.0
    stage2_stats = {
        'enabled': bool(mode in ('auto', 'hybrid') and len(session.agents) > 1 and enable_stage2),
        'pruning_enabled': bool(enable_pruning),
        'candidates': 0,
        'discovered_accepted': 0,
        'reclaimed_accepted': 0,
        'pruned_after_solve': 0,
    }
    if stage2_stats['enabled']:
        t_s2 = time.monotonic()

        def _prune_outliers():
            nonlocal solve_result
            if not enable_pruning:
                return
            pruned = graph.prune_outlier_inter_agent_edges(
                ref_id,
                max_translation_m=float(mapping_cfg.get('prune_max_translation_m', 0.8)),
                max_rotation_deg=float(mapping_cfg.get('prune_max_rotation_deg', 15.0)),
                max_log_scale=float(mapping_cfg.get('prune_max_log_scale', 0.25)),
            )
            if not pruned:
                return
            pruned_set = set(pruned)
            stage2_stats['pruned_after_solve'] += len(pruned_set)
            kept = []
            for rec in reg_result['accepted']:
                if (rec['source'], rec['target']) in pruned_set:
                    rej_rec = {k: v for k, v in rec.items() if k not in ('points_a', 'points_b')}
                    rej_rec['status'] = 'rejected'
                    rej_rec['reason'] = 'graph_residual_outlier'
                    reg_result['rejected'].append(rej_rec)
                else:
                    kept.append(rec)
            reg_result['accepted'] = kept
            solve_result = graph.solve(
                ref_id,
                dof=dof,
                prior_agents=prior_agents,
                agent_transform_mode=agent_transform_mode,
            )

        stage2_passes = (
            dict(max_distance_m=5.0, max_angle_deg=55.0, top_k=3, max_translation_m=4.0, max_rotation_deg=25.0, max_log_scale=0.15),
            dict(max_distance_m=3.0, max_angle_deg=45.0, top_k=2, max_translation_m=1.5, max_rotation_deg=15.0, max_log_scale=0.12),
        )
        for pass_idx, pass_cfg in enumerate(stage2_passes):
            reg_agents = [aid for aid, info in solve_result['agent_results'].items() if info['registered']]
            if len(reg_agents) < 2:
                break
            global_poses_by_agent = {
                aid: {graph.nodes[gid]['submap_id']: graph.nodes[gid]['global_pose'] for gid in graph.agent_nodes[aid]}
                for aid in reg_agents
            }
            s2 = find_pose_guided_constraints(
                session.agents,
                global_poses_by_agent,
                local_poses,
                paths_by_agent,
                descriptors,
                active_matcher,
                mapping_cfg,
                reg_result['accepted'],
                reg_result['rejected'],
                odom_edges_by_agent=odom_edges_by_agent,
                seed=seed,
                verify_cache=verify_cache,
                **pass_cfg,
            )
            reg_result['candidates'] += int(s2['candidates'])
            stage2_stats['candidates'] += int(s2['candidates'])
            stage2_stats['discovered_accepted'] += int(s2.get('discovered_accepted', 0))
            stage2_stats['reclaimed_accepted'] += int(s2.get('reclaimed_accepted', 0))
            reclaimed = s2['reclaimed_pairs']
            if reclaimed:
                reg_result['rejected'] = [
                    r for r in reg_result['rejected']
                    if (r['agent_a'], r['submap_a'], r['agent_b'], r['submap_b']) not in reclaimed
                ]
            reg_result['rejected'].extend(s2['rejected'])
            if s2['accepted']:
                reg_result['accepted'].extend(s2['accepted'])
                for constraint in s2['accepted']:
                    graph.add_inter_agent_constraint(constraint)
                solve_result = graph.solve(
                    ref_id,
                    dof=dof,
                    prior_agents=prior_agents,
                    agent_transform_mode=agent_transform_mode,
                )
                _prune_outliers()
            elif pass_idx == 0:
                break
        stage2_s = time.monotonic() - t_s2

    joint_refinement_s = 0.0
    joint_refinement_stats = None
    joint_corrections_payload = None
    if joint_refinement:
        if agent_transform_mode != 'submap_sim3':
            raise ValueError('joint_refinement requires agent_transform_mode=submap_sim3')
        t_jr = time.monotonic()
        reg_submaps_pre = []
        local_poses_for_joint = {}
        for agent in session.agents:
            aid = agent.agent_id
            if solve_result['agent_results'][aid]['registered']:
                for sm in loaded[aid]['submaps']:
                    reg_submaps_pre.append(sm)
                    local_poses_for_joint[sm['id']] = graph.nodes[sm['id']]['local_pose']

        pre_poses = {sm['id']: graph.nodes[sm['id']]['global_pose'].copy() for sm in reg_submaps_pre}
        pre_res = graph._edge_residuals()
        max_reg_rmse = float((gates or {}).get('max_registration_rmse_m', 0.5))
        pre_rmse_ok = pre_res.get('translation_rmse_m') is None or float(pre_res['translation_rmse_m']) <= max_reg_rmse

        jr_res = optimize_joint_pose_depth(
            graph.last_active_graph,
            solve_result['gauge_node'],
            reg_submaps_pre,
            local_poses_for_joint,
            cfg=mapping_cfg,
            lock_poses=joint_lock_poses,
        )
        joint_refinement_stats = jr_res['stats']
        # Update graph nodes and solve_result from refined poses, enforcing quality gate protection.
        if not joint_lock_poses and not joint_refinement_stats.get('fallback_triggered'):
            try:
                for sm_id, X_new in jr_res['poses'].items():
                    X_val = sim3.validate(X_new)
                    s_val = sim3.scale(X_val)
                    if not np.isfinite(s_val) or s_val <= 0.0:
                        raise ValueError('non-positive refined scale')
                    graph.nodes[sm_id]['global_pose'] = X_val
                post_res = graph._edge_residuals()
                post_rmse = post_res.get('translation_rmse_m')
                if pre_rmse_ok and post_rmse is not None and float(post_rmse) > max_reg_rmse:
                    raise ValueError(f'refined registration RMSE {post_rmse:.4f} > {max_reg_rmse:.4f}')
                for aid in sorted(graph.agent_nodes):
                    info = solve_result['agent_results'][aid]
                    if not info['registered']:
                        continue
                    first = graph.nodes[graph.agent_nodes[aid][0]]
                    T_G_Ai_new = sim3.validate(first['global_pose'] @ sim3.inverse(first['local_pose']))
                    info['T_G_Ai'] = T_G_Ai_new
                    info['scale'] = float(sim3.scale(T_G_Ai_new))
                solve_result['residuals'] = post_res
            except Exception:
                for sm_id, X_old in pre_poses.items():
                    graph.nodes[sm_id]['global_pose'] = X_old
                joint_refinement_stats['fallback_triggered'] = True
                joint_refinement_stats['fallback_reason'] = 'quality_gate_violation_after_joint_refinement'
                joint_refinement_stats['status'] = 'fallback'
                jr_res['log_corrections'] = {sid: np.zeros_like(arr) for sid, arr in jr_res['log_corrections'].items()}

        joint_corrections_payload = {
            'schema': session.schema,
            'schema_version': session.schema_version,
            'session_id': session.session_id,
            'lock_poses': bool(joint_lock_poses),
            'shared_frame_id_count': int(jr_res['shared_frame_id_count']),
            'frame_keys': jr_res['frame_keys'],
            'log_corrections': {sid: arr.tolist() for sid, arr in jr_res['log_corrections'].items()},
        }
        joint_refinement_s = time.monotonic() - t_jr

    gauge_node = solve_result['gauge_node']

    agent_results = {}
    placed_submaps = []
    global_nodes = {}
    global_submap_index = {}

    for agent in session.agents:
        aid = agent.agent_id
        placement = session.initial_placement.get(aid) if mode in ('prior', 'hybrid') else None
        solved = solve_result['agent_results'][aid]
        registered = solved['registered']
        reason = solved['reason']
        if not registered and reason == 'disconnected_from_gauge' and placement is None:
            reason = 'no_prior_or_inter_agent_constraint'
        T_G_Ai = solved['T_G_Ai']
        if not registered:
            source = None
        elif placement is not None:
            source = placement.source
        elif aid == ref_id:
            source = 'reference_gauge'
        else:
            source = 'visual'

        agent_results[aid] = dict(
            agent_id=aid,
            run_id=agent.run_id,
            registered=registered,
            reason=reason,
            source=source,
            scale=solved['scale'],
            T_G_Ai=T_G_Ai.tolist() if T_G_Ai is not None else None,
            submap_count=len(loaded[aid]['submaps']),
        )

        if registered:
            for sm in loaded[aid]['submaps']:
                node_info = graph.nodes[sm['id']]
                T_G_submap = node_info['global_pose']
                T_Ai_submap = node_info['local_pose']
                placed_sm, T_G_placed = apply_agent_transform_to_submap(sm, T_G_submap, T_Ai_submap)
                if joint_corrections_payload is not None and sm['id'] in joint_corrections_payload['log_corrections']:
                    placed_sm['log_corrections'] = np.asarray(
                        joint_corrections_payload['log_corrections'][sm['id']], dtype=float
                    )
                placed_submaps.append(placed_sm)
                global_nodes[placed_sm['id']] = T_G_placed
                global_submap_index[placed_sm['id']] = dict(
                    agent_id=aid,
                    local_submap_id=sm['local_id'],
                    timestamp=float(node_info.get('t', 0.0)),
                    frame_ids=placed_sm['frame_ids'],
                    T_Ai_submap=T_Ai_submap.tolist(),
                    T_G_submap=T_G_placed.tolist(),
                )

    revisit_stats = None
    revisit_s = 0.0
    rejected_frames = set()
    if revisit_correction and placed_submaps:
        t_rev = time.monotonic()
        revisit_cfg = dict(DEFAULT_REVISIT_CFG, **mapping_cfg)
        shrink = max(1, int(revisit_cfg.get('revisit_shrink', 2)))
        if any(min(sm['depth'].shape[1:]) < 80 for sm in placed_submaps):
            shrink = 1
        pair_scope = 'intra_group' if revisit_scope == 'intra_agent' else 'all'
        rev_key = None
        cached_rev = None
        if revisit_cache is not None:
            rev_key = revisit_cache.make_key(placed_submaps, global_nodes, pair_scope, shrink, revisit_cfg)
            cached_rev = revisit_cache.get(rev_key)
        if cached_rev is not None:
            corr_map, rejected_frames, revisit_stats = cached_rev
            for sm in placed_submaps:
                c_sm, _ = corr_map[sm['id']]
                sm['log_corrections'] = c_sm
        else:
            agr = revisit.Agreement(revisit_cfg, shrink=shrink, shared_only=True, pair_scope=pair_scope)
            try:
                for sm in placed_submaps:
                    T = global_nodes[sm['id']]
                    agr.place(sm['id'], sim3.pose(T), sim3.scale(T), sm, group=sm['agent_id'])
                corr_map = agr.corrections()
                pair_counts = agr.pair_counts()
                cand_rejected = agr.rejected(float(revisit_cfg.get('revisit_reject_log', 0.25)))
            finally:
                agr.clear_gpu_cache()
            all_c, all_deg = [], []
            for sm in placed_submaps:
                c_sm, deg_sm = corr_map[sm['id']]
                sm['log_corrections'] = c_sm
                all_c.append(c_sm)
                all_deg.append(deg_sm)
            c_cat = np.concatenate(all_c)
            deg_cat = np.concatenate(all_deg)
            total_frames = sum(len(sm['depth']) for sm in placed_submaps)
            if cand_rejected and len(cand_rejected) < total_frames:
                rejected_frames = cand_rejected
            revisit_stats = dict(
                scope=revisit_scope,
                images=int(len(c_cat)),
                with_pairs=float(np.mean(deg_cat > 0)),
                pairs_per_image_median=float(np.median(deg_cat[deg_cat > 0])) if (deg_cat > 0).any() else 0.,
                correction_abs_median=float(np.median(np.abs(c_cat))),
                correction_abs_max=float(np.abs(c_cat).max()),
                rejected_frames=int(len(rejected_frames)),
                total_pairs=int(pair_counts['total_pairs']),
                intra_agent_pairs=int(pair_counts['intra_group_pairs']),
                inter_agent_pairs=int(pair_counts['inter_group_pairs']),
            )
            if revisit_cache is not None and rev_key is not None:
                revisit_cache.put(rev_key, corr_map, rejected_frames, revisit_stats)
        revisit_s = time.monotonic() - t_rev

    t_fuse = time.monotonic()
    fuse_max_depth = mapping_cfg.get('fuse_depth_max_m')
    fuse_weighted = bool(mapping_cfg.get('fuse_weighted', True))
    raw_points_by_agent = (
        _count_agent_raw_points(
            placed_submaps, global_nodes, resolved_step, exclude_frames=rejected_frames, max_depth_m=fuse_max_depth
        )
        if placed_submaps
        else {}
    )
    xyz, rgb = (None, None)
    fusion_error = None
    if placed_submaps:
        try:
            xyz, rgb = fuse_map(
                placed_submaps,
                global_nodes,
                voxel_size=resolved_voxel,
                pixel_step=resolved_step,
                exclude_frames=rejected_frames,
                max_depth_m=fuse_max_depth,
                weighted=fuse_weighted,
            )
        except ValueError as exc:
            fusion_error = str(exc)
    voxel_fusion_s = time.monotonic() - t_fuse

    accepted_public = _strip_constraint_points(reg_result['accepted'])
    rejected_public = _strip_constraint_points(reg_result['rejected'])
    deferred_public = _strip_constraint_points(reg_result['deferred'])
    rejected_reasons = dict(Counter((r.get('reason') or 'unknown') for r in rejected_public))

    constraints_payload = dict(
        schema=session.schema,
        schema_version=session.schema_version,
        session_id=session.session_id,
        mode=mode,
        accepted=accepted_public,
        rejected=rejected_public,
        deferred=deferred_public,
    )
    agent_poses_payload = dict(
        schema=session.schema,
        schema_version=session.schema_version,
        session_id=session.session_id,
        reference_agent_id=ref_id,
        gauge_node=gauge_node,
        agents=agent_results,
    )
    global_index_payload = dict(
        schema=session.schema,
        schema_version=session.schema_version,
        session_id=session.session_id,
        voxel_m=resolved_voxel,
        pixel_step=resolved_step,
        submaps=global_submap_index,
    )

    registered_count = sum(1 for info in agent_results.values() if info['registered'])
    report = dict(
        schema=session.schema,
        schema_version=session.schema_version,
        session_id=session.session_id,
        mode=mode,
        dof=int(dof),
        seed=seed,
        agent_transform_mode=agent_transform_mode,
        pcm_mode=pcm_mode,
        reference_agent_id=ref_id,
        gauge_node=gauge_node,
        agent_count=len(session.agents),
        registered_agent_count=registered_count,
        unregistered_agent_count=len(session.agents) - registered_count,
        agents=agent_results,
        input_artifacts={a.agent_id: dict(run_id=a.run_id, path=str(a.artifact), legacy=a.legacy) for a in session.agents},
        output_dir=str(out_dir),
        graph=solve_result['graph_stats'],
        constraints_summary=dict(
            candidates=int(reg_result['candidates']),
            accepted=len(accepted_public),
            rejected=len(rejected_public),
            deferred=len(deferred_public),
            rejected_reasons=rejected_reasons,
            accepted_details=accepted_public,
        ),
        pcm_stats=reg_result.get('pcm_stats'),
        stage2_stats=stage2_stats,
        residuals=solve_result['residuals'],
        fused_points=int(len(xyz)) if xyz is not None else 0,
        per_agent_points=raw_points_by_agent,
        fusion_error=fusion_error,
        revisit_correction=bool(revisit_correction),
        revisit_stats=revisit_stats,
        joint_refinement=bool(joint_refinement),
        joint_refinement_stats=joint_refinement_stats,
        resolved_config={
            'mode': mode,
            'dof': int(dof),
            'seed': seed,
            'voxel_m': resolved_voxel,
            'pixel_step': resolved_step,
            'revisit_correction': bool(revisit_correction),
            'revisit_scope': revisit_scope,
            'fuse_weighted': fuse_weighted,
            'pcm_mode': pcm_mode,
            'agent_transform_mode': agent_transform_mode,
            'enable_pose_guided_stage2': enable_stage2,
            'enable_post_solve_pruning': enable_pruning,
            'gravity_prior_deg': mapping_cfg.get('gravity_prior_deg', 2.0),
            'joint_refinement': joint_refinement,
            'joint_lock_poses': joint_lock_poses,
        },
    )

    passed, failures = evaluate_quality_gates(report, gates=gates)
    if fusion_error is not None and f'fusion error: {fusion_error}' not in failures:
        failures.append(fusion_error)
        passed = False
    report['passed'] = passed
    report['quality_gate_failures'] = failures

    report['timings'] = {
        'load_s': float(load_s),
        'descriptors_s': float(descriptors_s),
        'registration_s': float(registration_s),
        'graph_solve_s': float(graph_solve_s),
        'stage2_s': float(stage2_s),
        'revisit_s': float(revisit_s),
        'joint_refinement_s': float(joint_refinement_s),
        'voxel_fusion_s': float(voxel_fusion_s),
        'write_s': 0.0,
        'total_s': float(time.monotonic() - t_start_total),
        'preloaded_hit': bool(preloaded_hit),
        'descriptor_cache_hits': int(desc_cache_hits),
        'descriptor_cache_misses': int(desc_cache_misses),
        'verify_cache_hits': int(verify_cache.hits - v_hits_0) if verify_cache is not None else 0,
        'verify_cache_misses': int(verify_cache.misses - v_misses_0) if verify_cache is not None else 0,
        'revisit_cache_hits': int(revisit_cache.hits - r_hits_0) if revisit_cache is not None else 0,
        'revisit_cache_misses': int(revisit_cache.misses - r_misses_0) if revisit_cache is not None else 0,
    }

    t_write = time.monotonic()
    write_session_outputs(
        out_dir,
        session,
        agent_poses_payload,
        constraints_payload,
        global_index_payload,
        report,
        xyz=xyz,
        rgb=rgb,
        joint_corrections=joint_corrections_payload,
    )
    write_s = time.monotonic() - t_write
    report['timings']['write_s'] = float(write_s)
    report['timings']['total_s'] = float(time.monotonic() - t_start_total)
    if strict and not passed:
        raise QualityGateError(report)
    return report
