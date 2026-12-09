"""Offline multi-agent session fusion."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..mapper import revisit, sim3
from ..mapper.features import Features
from ..mapper.fusion import fuse_map, owners, world_points
from .global_graph import GlobalGraph
from .registration import find_inter_agent_constraints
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


def _count_agent_raw_points(placed_submaps, global_nodes, pixel_step):
    counts = {}
    for m, i in owners(placed_submaps):
        sm = placed_submaps[m]
        xyz, _ = world_points(sm, i, global_nodes[sm['id']], pixel_step=pixel_step)
        valid = np.isfinite(xyz).all(axis=1)
        aid = sm['agent_id']
        counts[aid] = counts.get(aid, 0) + int(valid.sum())
    return counts


def _strip_constraint_points(records):
    return [{k: v for k, v in rec.items() if k not in ('points_a', 'points_b')} for rec in records]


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
):
    """Fuse a validated multi-agent session into ``out_dir`` without modifying source runs."""
    if mode not in ('prior', 'auto', 'hybrid'):
        raise ValueError(f'unsupported fusion mode: {mode!r}')
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'session output directory already exists and is non-empty: {out_dir}')

    session = session_or_path if isinstance(session_or_path, SessionSpec) else load_session(session_or_path, allow_legacy=allow_legacy)
    loaded = {agent.agent_id: load_agent_run(agent) for agent in session.agents}
    resolved_voxel, resolved_step = _default_fusion_params(loaded, voxel_m, pixel_step)

    ref_id = session.reference_agent_id
    mapping_cfg = dict(
        next((((data['run_meta'].get('config') or {}).get('mapping') or {}) for data in loaded.values()), {}),
        **(cfg or {}),
    )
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

    reg_result = {'candidates': 0, 'accepted': [], 'rejected': [], 'deferred': []}
    if mode in ('auto', 'hybrid') and len(session.agents) > 1:
        active_matcher = matcher if matcher is not None else Features(mapping_cfg)
        local_poses = {aid: data['local_poses'] for aid, data in loaded.items()}
        cache_dir = out_dir / '.descriptor_cache'
        reg_result = find_inter_agent_constraints(
            session.agents,
            local_poses,
            active_matcher,
            mapping_cfg,
            initial_placements=initial_placements_map if mode == 'hybrid' else None,
            mode=mode,
            cache_dir=cache_dir,
        )
        for constraint in reg_result['accepted']:
            graph.add_inter_agent_constraint(constraint)

    solve_result = graph.solve(ref_id, dof=dof, prior_agents=prior_agents)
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
                placed_submaps.append(placed_sm)
                global_nodes[placed_sm['id']] = T_G_placed
                global_submap_index[placed_sm['id']] = dict(
                    agent_id=aid,
                    local_submap_id=sm['local_id'],
                    frame_ids=placed_sm['frame_ids'],
                    T_Ai_submap=T_Ai_submap.tolist(),
                    T_G_submap=T_G_placed.tolist(),
                )

    revisit_stats = None
    if revisit_correction and placed_submaps:
        revisit_cfg = dict(DEFAULT_REVISIT_CFG, **mapping_cfg)
        placed_list = [global_nodes[sm['id']] for sm in placed_submaps]
        applied, revisit_stats = revisit.corrections(
            placed_submaps,
            [sim3.pose(T) for T in placed_list],
            [sim3.scale(T) for T in placed_list],
            revisit_cfg,
        )
        for sm, corr in zip(placed_submaps, applied):
            sm['log_corrections'] = corr

    raw_points_by_agent = _count_agent_raw_points(placed_submaps, global_nodes, resolved_step) if placed_submaps else {}
    xyz, rgb = (None, None)
    fusion_error = None
    if placed_submaps:
        try:
            xyz, rgb = fuse_map(placed_submaps, global_nodes, voxel_size=resolved_voxel, pixel_step=resolved_step)
        except ValueError as exc:
            fusion_error = str(exc)

    accepted_public = _strip_constraint_points(reg_result['accepted'])
    rejected_public = _strip_constraint_points(reg_result['rejected'])
    deferred_public = _strip_constraint_points(reg_result['deferred'])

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
            accepted_details=accepted_public,
        ),
        residuals=solve_result['residuals'],
        fused_points=int(len(xyz)) if xyz is not None else 0,
        per_agent_points=raw_points_by_agent,
        fusion_error=fusion_error,
        revisit_correction=bool(revisit_correction),
        revisit_stats=revisit_stats,
    )

    passed, failures = evaluate_quality_gates(report, gates=gates)
    if fusion_error is not None and f'fusion error: {fusion_error}' not in failures:
        failures.append(fusion_error)
        passed = False
    report['passed'] = passed
    report['quality_gate_failures'] = failures

    write_session_outputs(out_dir, session, agent_poses_payload, constraints_payload, global_index_payload, report, xyz=xyz, rgb=rgb)
    if strict and not passed:
        raise QualityGateError(report)
    return report
