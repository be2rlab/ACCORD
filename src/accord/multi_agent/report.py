"""Quality gates, trajectory transforms, and output artifact writers for multi-agent sessions."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..artifacts import SCHEMA, SCHEMA_VERSION
from ..geometry import json_safe, tum_line
from ..mapper import sim3
from ..mapper.fusion import write_ply

DEFAULT_QUALITY_GATES = {
    'min_inliers': 30,
    'min_inlier_ratio': 0.25,
    'max_registration_rmse_m': 0.5,
    'require_non_empty_map': True,
}


def _sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_quality_gates(report, gates=None):
    """Evaluate multi-agent fusion quality gates and return ``(passed, failures)``."""
    cfg = dict(DEFAULT_QUALITY_GATES, **(gates or {}))
    failures = []

    gauge = report.get('gauge_node')
    if not gauge:
        failures.append('no valid global gauge')

    agents = report.get('agents') or {}
    registered_ids = {aid for aid, info in agents.items() if info.get('registered')}
    unregistered_ids = {aid for aid, info in agents.items() if not info.get('registered')}

    for aid in sorted(registered_ids):
        info = agents[aid]
        T = info.get('T_G_Ai')
        try:
            validated = sim3.validate(T)
            s = sim3.scale(validated)
            if not np.isfinite(s) or s <= 0:
                failures.append(f'agent {aid} has non-positive scale')
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            failures.append(f'agent {aid} has invalid transform: {exc}')

    contrib = report.get('per_agent_points') or {}
    for aid in sorted(unregistered_ids):
        if contrib.get(aid, 0) > 0:
            failures.append(f'unregistered agent {aid} contributed points to global map')

    constraints = report.get('constraints_summary') or {}
    for item in constraints.get('accepted_details') or []:
        if item.get('provenance') == 'visual':
            if int(item.get('inliers', 0)) < int(cfg['min_inliers']):
                failures.append(
                    f'constraint {item.get("source")}->{item.get("target")} inliers '
                    f'{item.get("inliers")} < {cfg["min_inliers"]}'
                )
            if float(item.get('inlier_ratio', 0.0)) < float(cfg['min_inlier_ratio']):
                failures.append(
                    f'constraint {item.get("source")}->{item.get("target")} inlier_ratio '
                    f'{item.get("inlier_ratio"):.3f} < {cfg["min_inlier_ratio"]}'
                )

    reg_rmse = (report.get('residuals') or {}).get('translation_rmse_m')
    if reg_rmse is not None and float(reg_rmse) > float(cfg['max_registration_rmse_m']):
        failures.append(f'registration RMSE {reg_rmse:.4f} m > {cfg["max_registration_rmse_m"]} m')

    if cfg['require_non_empty_map'] and int(report.get('fused_points', 0)) <= 0:
        failures.append('empty fused map')

    return len(failures) == 0, failures


def transform_tum_trajectory(src_path, dst_path, T_G_Ai):
    """Transform a TUM trajectory from agent frame ``Ai`` into global frame ``G`` via Sim(3)."""
    T = sim3.validate(T_G_Ai)
    s = sim3.scale(T)
    R = T[:3, :3] / s
    t = T[:3, 3]

    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    raw = src_path.read_text(encoding='utf-8').splitlines()
    with dst_path.open('w', encoding='utf-8') as stream:
        for line in raw:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            parts = stripped.split()
            if len(parts) != 8:
                continue
            stamp = float(parts[0])
            p_local = np.array([float(parts[1]), float(parts[2]), float(parts[3])], float)
            q_local = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], float)
            R_local = Rotation.from_quat(q_local).as_matrix()
            pose_global = np.eye(4)
            pose_global[:3, :3] = R @ R_local
            pose_global[:3, 3] = s * (R @ p_local) + t
            stream.write(tum_line(stamp, pose_global))


def transform_tum_trajectory_by_submaps(src_path, dst_path, submap_entries):
    """Transform a TUM trajectory using time-interpolated per-submap Sim(3) corrections."""
    corrections_by_time = {}
    for entry in submap_entries or ():
        t_val = entry.get('timestamp')
        if t_val is None or not np.isfinite(float(t_val)):
            continue
        T_local = sim3.validate(np.asarray(entry['T_Ai_submap'], float))
        T_global = sim3.validate(np.asarray(entry['T_G_submap'], float))
        C = sim3.validate(T_global @ sim3.inverse(T_local))
        corrections_by_time[float(t_val)] = C

    if not corrections_by_time:
        raise ValueError('submap_entries contains no timestamped transforms')

    sorted_times = np.array(sorted(corrections_by_time), dtype=float)
    corr_list = [corrections_by_time[t] for t in sorted_times]
    if len(sorted_times) == 1:
        return transform_tum_trajectory(src_path, dst_path, corr_list[0])

    scales = np.array([sim3.scale(C) for C in corr_list], dtype=float)
    log_scales = np.log(scales)
    rots = Rotation.from_matrix(np.array([C[:3, :3] / s for C, s in zip(corr_list, scales)], float))
    trans = np.array([C[:3, 3] for C in corr_list], dtype=float)
    slerp = Slerp(sorted_times, rots)

    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in src_path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        parts = stripped.split()
        if len(parts) != 8:
            continue
        rows.append((
            float(parts[0]),
            np.array([float(parts[1]), float(parts[2]), float(parts[3])], float),
            np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], float),
        ))

    if not rows:
        dst_path.write_text('', encoding='utf-8')
        return

    stamps = np.array([r[0] for r in rows], dtype=float)
    clamped = np.clip(stamps, sorted_times[0], sorted_times[-1])
    R_corr_all = slerp(clamped).as_matrix()
    s_corr_all = np.exp(np.interp(clamped, sorted_times, log_scales))
    t_corr_all = np.column_stack([np.interp(clamped, sorted_times, trans[:, d]) for d in range(3)])

    with dst_path.open('w', encoding='utf-8') as stream:
        for (stamp, p_local, q_local), R_corr, s_corr, t_corr in zip(rows, R_corr_all, s_corr_all, t_corr_all):
            R_local = Rotation.from_quat(q_local).as_matrix()
            pose_global = np.eye(4)
            pose_global[:3, :3] = R_corr @ R_local
            pose_global[:3, 3] = s_corr * (R_corr @ p_local) + t_corr
            stream.write(tum_line(stamp, pose_global))


def _atomic_write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def write_session_outputs(
    out_dir,
    session,
    agent_poses,
    constraints,
    global_index,
    report,
    xyz=None,
    rgb=None,
    joint_corrections=None,
):
    """Write all multi-agent session artifacts without mutating source agent directories."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written_files = []

    if xyz is not None and rgb is not None and len(xyz) > 0:
        ply_path = out_dir / 'global_map.ply'
        write_ply(ply_path, xyz, rgb)
        written_files.append(ply_path)

    index_path = out_dir / 'global_map_index.json'
    _atomic_write_json(index_path, global_index)
    written_files.append(index_path)

    poses_path = out_dir / 'agent_poses.json'
    _atomic_write_json(poses_path, agent_poses)
    written_files.append(poses_path)

    submaps_by_agent = {}
    for entry in (global_index.get('submaps') or {}).values():
        aid = entry.get('agent_id')
        if aid:
            submaps_by_agent.setdefault(aid, []).append(entry)

    traj_dir = out_dir / 'global_trajectories'
    traj_dir.mkdir(parents=True, exist_ok=True)
    for agent in session.agents:
        info = (agent_poses.get('agents') or {}).get(agent.agent_id)
        if not info or not info.get('registered'):
            continue
        T_G_Ai = np.asarray(info['T_G_Ai'], float)
        src_tum = agent.artifact / 'map_trajectory_final.tum'
        if not src_tum.is_file():
            src_tum = agent.artifact / 'map_trajectory.tum'
        if not src_tum.is_file():
            src_tum = agent.artifact / 'trajectory.tum'
        if src_tum.is_file():
            dst_tum = traj_dir / f'{agent.agent_id}.tum'
            agent_entries = [
                e for e in submaps_by_agent.get(agent.agent_id, [])
                if e.get('timestamp') is not None
            ]
            if agent_entries:
                transform_tum_trajectory_by_submaps(src_tum, dst_tum, agent_entries)
            else:
                transform_tum_trajectory(src_tum, dst_tum, T_G_Ai)
            written_files.append(dst_tum)

    constraints_path = out_dir / 'constraints.json'
    _atomic_write_json(constraints_path, constraints)
    written_files.append(constraints_path)

    report_path = out_dir / 'report.json'
    _atomic_write_json(report_path, report)
    written_files.append(report_path)

    if joint_corrections is not None:
        jc_path = out_dir / 'joint_corrections.json'
        _atomic_write_json(jc_path, joint_corrections)
        written_files.append(jc_path)

    entries = [
        dict(
            path=path.relative_to(out_dir).as_posix(),
            size=path.stat().st_size,
            sha256=_sha256(path),
        )
        for path in sorted(written_files, key=lambda p: p.relative_to(out_dir).as_posix())
    ]
    manifest = dict(
        schema=SCHEMA,
        schema_version=SCHEMA_VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        session_id=session.session_id,
        reference_agent_id=session.reference_agent_id,
        status='completed' if report.get('passed') else 'failed',
        files=entries,
    )
    _atomic_write_json(out_dir / 'manifest.json', manifest)
    return out_dir


def verify_session_output_manifest(manifest_path):
    """Read and verify SHA-256 checksums of a fused session output manifest."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('invalid session output manifest schema')
    root = manifest_path.parent
    for entry in manifest.get('files') or []:
        target = root / entry['path']
        if not target.is_file():
            raise FileNotFoundError(target)
        if target.stat().st_size != entry.get('size') or _sha256(target) != entry.get('sha256'):
            raise ValueError(f'session output checksum mismatch: {entry["path"]}')
    return manifest
