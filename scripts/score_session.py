#!/usr/bin/env python3
"""Evaluate a fused multi-agent session against dataset ground truth."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from accord.datasets import open_dataset
from accord.eval import metrics
from accord.geometry import quat_to_rot
from accord.mapper import sim3
from accord.mapper.fusion import read_ply, reduce_voxels

THRESHOLDS_M = (0.05, 0.10, 0.20, 0.50)
DEFAULT_REFERENCE_VOXEL_M = 0.02
DEFAULT_REG_MAX_CROSS_ATE_M = 2.0
DEFAULT_REG_MAX_CROSS_ORI_DEG = 20.0
DEFAULT_LOOP_MAX_TRANS_M = 1.0
DEFAULT_LOOP_MAX_ROT_DEG = 20.0
DEFAULT_LOOP_MAX_LOG_SCALE = 0.25

_REF_CLOUD_CACHE: dict[tuple, tuple[np.ndarray, cKDTree, list[dict]]] = {}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(raw: str | Path, base_dir: Path | None) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    if base_dir is not None:
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
    return (ROOT / p).resolve()


def _discover_artifacts(session_out: Path, report: dict, session_path: Path | None) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    candidates = [session_path] if session_path else [
        session_out / 'session.yaml',
        session_out.parent / 'session.yaml',
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            raw = yaml.safe_load(cand.read_text(encoding='utf-8')) or {}
            base = cand.resolve().parent
            for item in raw.get('agents') or ():
                aid = item.get('agent_id')
                art = item.get('artifact')
                if aid and art:
                    p = Path(art)
                    if not p.is_absolute():
                        p_rel = (base / p).resolve()
                        p = p_rel if p_rel.exists() else (ROOT / p).resolve()
                    artifacts[aid] = p
            if artifacts:
                break

    for aid, info in (report.get('input_artifacts') or {}).items():
        if aid not in artifacts and isinstance(info, dict) and info.get('path'):
            raw_p = Path(info['path'])
            if raw_p.exists():
                artifacts[aid] = raw_p.resolve()
            else:
                # Handle paths recorded inside Docker (/workspace/...) on host or vice versa.
                parts = raw_p.parts
                if 'runs' in parts:
                    idx = parts.index('runs')
                    cand_p = ROOT.joinpath(*parts[idx:])
                    if cand_p.exists():
                        artifacts[aid] = cand_p.resolve()

    for aid in (report.get('agents') or {}):
        if aid not in artifacts:
            sibling = session_out.parent / aid
            if (sibling / 'run.json').is_file():
                artifacts[aid] = sibling
    return artifacts


def _pick_local_tum(artifact: Path) -> Path | None:
    for name in ('map_trajectory_final.tum', 'map_trajectory.tum', 'trajectory.tum'):
        p = artifact / name
        if p.is_file():
            return p
    return None


def _orientation_errors_deg(rot: np.ndarray, est_q, ref_r) -> list[float]:
    errs = []
    for q, ref in zip(est_q, ref_r):
        cos = (np.trace((rot @ quat_to_rot(q).T).T @ ref) - 1.0) / 2.0
        errs.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    return errs


def _err_summary(vals: np.ndarray) -> dict | None:
    if len(vals) == 0 or not np.isfinite(vals).all():
        return None
    return {
        'rmse_m': float(np.sqrt(np.mean(vals ** 2))),
        'mean_m': float(np.mean(vals)),
        'median_m': float(np.median(vals)),
        'p95_m': float(np.percentile(vals, 95)),
        'max_m': float(np.max(vals)),
    }


def _surface_dist_summary(vals: np.ndarray) -> dict | None:
    if len(vals) == 0 or not np.isfinite(vals).all():
        return None
    return {
        'mean_m': float(np.mean(vals)),
        'median_m': float(np.median(vals)),
        'p95_m': float(np.percentile(vals, 95)),
    }


def _validate_se3_matrix(raw, label: str) -> np.ndarray:
    T = sim3.validate(raw)
    if abs(sim3.scale(T) - 1.0) > 1e-4:
        raise ValueError(f'{label} must be rigid SE(3) with unit scale, got scale={sim3.scale(T):.6f}')
    out = np.eye(4, dtype=float)
    out[:3, :3] = sim3.pose(T)[:3, :3]
    out[:3, 3] = T[:3, 3]
    return out


def load_reference_manifest(manifest_path: Path) -> dict:
    """Load and validate a scorer-only multi-reference manifest."""
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing reference manifest: {manifest_path}')
    raw = yaml.safe_load(manifest_path.read_text(encoding='utf-8')) or {}
    if not isinstance(raw, dict):
        raise ValueError('reference manifest must be a mapping')
    common_frame = str(raw.get('common_frame') or 'common_ref')
    ref_voxel = float(raw.get('reference_voxel_m', DEFAULT_REFERENCE_VOXEL_M))
    if ref_voxel <= 0:
        raise ValueError('reference_voxel_m must be positive')
    entries = raw.get('references')
    if not isinstance(entries, list) or not entries:
        raise ValueError('reference manifest must contain a non-empty references list')

    by_agent: dict[str, dict] = {}
    parsed_refs = []
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError('each reference entry must be a mapping')
        ref_id = str(item.get('reference_id') or '').strip()
        frame = str(item.get('frame') or '').strip()
        if not ref_id or not frame:
            raise ValueError('each reference entry requires reference_id and frame')
        ply_raw = item.get('ply_path')
        ply_path = _resolve_path(ply_raw, manifest_path.parent) if ply_raw else None
        sha_decl = item.get('sha256')
        sha_actual = None
        if ply_path is not None:
            if not ply_path.is_file():
                raise FileNotFoundError(f'reference PLY not found for {ref_id}: {ply_path}')
            sha_actual = _sha256_file(ply_path)
            if sha_decl and str(sha_decl).lower() != sha_actual.lower():
                raise ValueError(f'reference PLY checksum mismatch for {ref_id}: expected {sha_decl}, got {sha_actual}')
        T_common_ref = _validate_se3_matrix(item.get('T_common_ref'), f'T_common_ref for {ref_id}')
        agents = [str(a) for a in (item.get('agents') or [])]
        if not agents:
            raise ValueError(f'reference {ref_id} must list at least one agent')
        rec = {
            'reference_id': ref_id,
            'frame': frame,
            'ply_path': ply_path,
            'sha256': sha_actual,
            'agents': agents,
            'T_common_ref': T_common_ref,
            'transform_source': str(item.get('transform_source') or 'unknown'),
            'alignment_error_m': item.get('alignment_error_m'),
            'alignment_rmse_m': item.get('alignment_rmse_m'),
        }
        parsed_refs.append(rec)
        for aid in agents:
            if aid in by_agent:
                raise ValueError(f'agent {aid} assigned to multiple references in {manifest_path}')
            by_agent[aid] = rec

    return {
        'path': str(manifest_path),
        'sha256': _sha256_file(manifest_path),
        'common_frame': common_frame,
        'reference_voxel_m': ref_voxel,
        'references': parsed_refs,
        'by_agent': by_agent,
    }


def _voxel_downsample(points: np.ndarray, voxel_m: float) -> np.ndarray:
    if len(points) == 0 or voxel_m <= 0:
        return points
    keys = np.floor(points / float(voxel_m)).astype(np.int64)
    vals = np.column_stack((points, np.ones((len(points), 1), dtype=float)))
    _, sums = reduce_voxels(keys, vals)
    return sums[:, :3] / sums[:, 3:4]


def _default_ref_frame_id(ds, meta: dict) -> tuple[str, str | None]:
    cand_surf = getattr(ds, 'surface_path', ds.root / 'pointcloud0/data.ply')
    ply_sha = _sha256_file(Path(cand_surf)) if cand_surf is not None and Path(cand_surf).is_file() else None
    ds_name = str(meta.get('dataset') or getattr(ds, 'name', 'unknown'))
    seq = str(meta.get('sequence') or getattr(ds, 'seq', 'unknown'))
    if ds_name == 'euroc':
        # Sequences in the same EuRoC room (e.g. V1_01_easy and V1_02_medium) share the same Vicon room frame & scan.
        room = seq.split('_')[0]
        return f'euroc:{room}:{ply_sha or seq}', ply_sha
    if ds_name in ('rig_iphone', 'rig_android'):
        return f'phone_rig:{seq}', ply_sha
    return f'{ds_name}:{seq}', ply_sha


def _interp_gt_pose(gt, stamp_s: float, max_gap_s: float = 0.25) -> np.ndarray | None:
    if len(gt.t) == 0:
        return None
    j = int(np.argmin(np.abs(gt.t - stamp_s)))
    if abs(float(gt.t[j]) - stamp_s) > max_gap_s:
        return None
    T = np.eye(4, dtype=float)
    T[:3, :3] = gt.R[j]
    T[:3, 3] = gt.p[j]
    return T


def _evaluate_loops_against_gt(
    session_out: Path,
    datasets: dict,
    artifacts: dict[str, Path],
    common_tf_by_agent: dict[str, np.ndarray | None],
    negative_session: bool,
    max_trans_m: float = DEFAULT_LOOP_MAX_TRANS_M,
    max_rot_deg: float = DEFAULT_LOOP_MAX_ROT_DEG,
    max_log_scale: float = DEFAULT_LOOP_MAX_LOG_SCALE,
) -> dict:
    constraints_path = session_out / 'constraints.json'
    if not constraints_path.is_file():
        return {
            'status': 'unavailable',
            'reason': 'missing_constraints_json',
            'precision': None,
            'recall_on_verified_candidates': None,
            'f1_on_verified_candidates': None,
            'denominator_scope': None,
            'label_source': None,
        }
    payload = json.loads(constraints_path.read_text(encoding='utf-8'))
    accepted = list(payload.get('accepted') or [])
    rejected = list(payload.get('rejected') or [])
    all_cands = [(rec, True) for rec in accepted] + [(rec, False) for rec in rejected]

    if negative_session:
        fp = sum(1 for rec, _ in [(r, True) for r in accepted] if rec.get('provenance', 'visual') == 'visual')
        tn = len(rejected)
        precision = 0.0 if fp > 0 else None
        return {
            'status': 'available',
            'reason': None,
            'negative_session': True,
            'label_source': 'negative_session_all_false',
            'denominator_scope': 'all_evaluated_candidates',
            'criteria': None,
            'n_total_candidates': len(all_cands),
            'n_labeled_candidates': len(all_cands),
            'n_unlabeled_candidates': 0,
            'tp': 0,
            'fp': int(fp),
            'tn': int(tn),
            'fn': 0,
            'precision': precision,
            'recall_on_verified_candidates': None,
            'f1_on_verified_candidates': None,
        }

    # Build submap center GT camera poses in common_frame.
    submap_cam_gt: dict[tuple[str, str], np.ndarray] = {}
    for aid, ds in datasets.items():
        T_c_ref = common_tf_by_agent.get(aid)
        art = artifacts.get(aid)
        if T_c_ref is None or art is None:
            continue
        idx_path = art / 'map' / 'map_index.json'
        if not idx_path.is_file():
            continue
        try:
            gt = ds.groundtruth()
        except LookupError:
            continue
        T_body_cam = np.eye(4, dtype=float)
        T_body_cam[:3, :3] = ds.R_CtoI
        T_body_cam[:3, 3] = ds.p_IC
        submaps = (json.loads(idx_path.read_text(encoding='utf-8')).get('submaps') or {})
        for sid, entry in submaps.items():
            t_val = entry.get('timestamp')
            if t_val is None:
                continue
            T_ref_body = _interp_gt_pose(gt, float(t_val))
            if T_ref_body is None:
                continue
            submap_cam_gt[(aid, sid)] = T_c_ref @ T_ref_body @ T_body_cam

    tp = fp = tn = fn = 0
    unlabeled = 0
    for rec, is_acc in all_cands:
        T_src_dst = rec.get('T_source_target')
        if T_src_dst is None:
            unlabeled += 1
            continue
        ka = (rec.get('agent_a'), rec.get('submap_a'))
        kb = (rec.get('agent_b'), rec.get('submap_b'))
        Ta_gt = submap_cam_gt.get(ka)
        Tb_gt = submap_cam_gt.get(kb)
        if Ta_gt is None or Tb_gt is None:
            unlabeled += 1
            continue
        T_gt_rel = sim3.inverse(Ta_gt) @ Tb_gt
        delta = sim3.log(sim3.inverse(T_gt_rel) @ sim3.validate(T_src_dst))
        t_err = float(np.linalg.norm(delta[:3]))
        r_err = float(np.degrees(np.linalg.norm(delta[3:6])))
        s_err = float(abs(delta[6]))
        gt_ok = (t_err <= max_trans_m) and (r_err <= max_rot_deg) and (s_err <= max_log_scale)
        if is_acc and gt_ok:
            tp += 1
        elif is_acc and not gt_ok:
            fp += 1
        elif not is_acc and not gt_ok:
            tn += 1
        else:
            fn += 1

    labeled = tp + fp + tn + fn
    if labeled == 0:
        return {
            'status': 'unavailable',
            'reason': 'no_verified_candidates_with_gt',
            'negative_session': False,
            'label_source': 'gt_relative_pose',
            'denominator_scope': 'verified_candidates_with_gt',
            'criteria': {
                'max_translation_m': max_trans_m,
                'max_rotation_deg': max_rot_deg,
                'max_log_scale': max_log_scale,
            },
            'n_total_candidates': len(all_cands),
            'n_labeled_candidates': 0,
            'n_unlabeled_candidates': int(unlabeled),
            'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0,
            'precision': None,
            'recall_on_verified_candidates': None,
            'f1_on_verified_candidates': None,
        }

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec_val = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        float(2.0 * prec * rec_val / (prec + rec_val))
        if prec is not None and rec_val is not None and (prec + rec_val) > 0
        else (0.0 if prec == 0.0 or rec_val == 0.0 else None)
    )
    return {
        'status': 'available',
        'reason': None,
        'negative_session': False,
        'label_source': 'gt_relative_pose',
        'denominator_scope': 'verified_candidates_with_gt',
        'criteria': {
            'max_translation_m': max_trans_m,
            'max_rotation_deg': max_rot_deg,
            'max_log_scale': max_log_scale,
        },
        'n_total_candidates': len(all_cands),
        'n_labeled_candidates': int(labeled),
        'n_unlabeled_candidates': int(unlabeled),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn),
        'precision': prec,
        'recall_on_verified_candidates': rec_val,
        'f1_on_verified_candidates': f1,
    }


def _load_agent_dataset(meta: dict, data_root: Path):
    ds_name = meta.get('dataset')
    seq = meta.get('sequence')
    if not ds_name or not seq:
        return None
    ds_root = data_root / ds_name if (data_root / ds_name).is_dir() else data_root
    try:
        ds = open_dataset(ds_name, ds_root, seq)
        ds.groundtruth()
        return ds
    except (FileNotFoundError, LookupError, ValueError):
        if ds_name == 'euroc':
            try:
                ds = open_dataset(ds_name, ds_root, seq, reference='dataset')
                ds.groundtruth()
                return ds
            except (FileNotFoundError, LookupError, ValueError):
                return None
        return None


def _summarize_matched_agent(m: dict, rot: np.ndarray, trans: np.ndarray) -> dict:
    pos_errs = np.linalg.norm(rot @ m['est_p'] + trans - m['ref_p'], axis=0)
    summary = _err_summary(pos_errs)
    summary['n_matched'] = int(m['est_p'].shape[1])
    summary['n_states'] = int(m['n_states'])
    summary['match_ratio'] = float(m['est_p'].shape[1] / max(m['n_states'], 1))
    if m['orientation_reliable']:
        ori = _orientation_errors_deg(rot, *m['orientations'])
        summary['orientation_rmse_deg'] = float(np.sqrt(np.mean(np.square(ori))))
        summary['orientation_reason'] = None
    else:
        summary['orientation_rmse_deg'] = None
        summary['orientation_reason'] = 'orientation_unreliable'
    return summary, pos_errs


def score_solo_session(
    session_path: Path,
    data_root: Path,
    reference_manifest: Path | None = None,
    reference_voxel_m: float | None = None,
    thresholds: tuple[float, ...] = THRESHOLDS_M,
) -> dict:
    """Evaluate local single-agent runs (variant S) without global fusion."""
    from accord.multi_agent.session import load_session

    spec = load_session(session_path, allow_legacy=True)
    ref_manifest = load_reference_manifest(reference_manifest) if reference_manifest is not None else None
    applied_voxel = (
        float(reference_voxel_m)
        if reference_voxel_m is not None
        else (float(ref_manifest['reference_voxel_m']) if ref_manifest is not None else None)
    )
    local_ates = {}
    surfaces = {}
    for ag in spec.agents:
        aid = ag.agent_id
        art = ag.artifact
        meta = json.loads((art / 'run.json').read_text(encoding='utf-8'))
        ds = _load_agent_dataset(meta, data_root)
        if ds is None:
            local_ates[aid] = {'position_m': None, 'rmse_m': None, 'orientation_deg': None, 'reason': 'missing_groundtruth'}
            continue
        t_start = float(meta.get('interval_start', 0.0))
        local_tum = _pick_local_tum(art)
        if local_tum is not None:
            rows = metrics.read_trajectory(local_tum)
            est_p, ref_p, orientations, _times, n_states = metrics.matched_points(ds, rows, t_start)
            if est_p is not None:
                rot, trans, _rmse = metrics.se3_align(est_p, ref_p)
                pos_errs = np.linalg.norm(rot @ est_p + trans - ref_p, axis=0)
                base_ate = metrics.ate(ds, rows, t_start)
                base_ate.update(_err_summary(pos_errs))
                base_ate['match_ratio'] = float(est_p.shape[1] / max(n_states, 1))
                local_ates[aid] = base_ate
                ply_local = art / 'map.ply'
                cand_surf = getattr(ds, 'surface_path', ds.root / 'pointcloud0/data.ply')
                if ref_manifest is not None and aid in ref_manifest['by_agent']:
                    cand_surf = ref_manifest['by_agent'][aid]['ply_path']
                if ply_local.is_file() and cand_surf is not None and Path(cand_surf).is_file():
                    est_xyz = read_ply(ply_local) @ rot.T + trans.reshape(1, 3)
                    cand_path = Path(cand_surf)
                    cand_sha = _sha256_file(cand_path)
                    solo_cache_key = (('solo', str(cand_path), cand_sha), applied_voxel)
                    cached_ref = _REF_CLOUD_CACHE.get(solo_cache_key)
                    if cached_ref is None:
                        raw_ref_xyz = read_ply(cand_path)
                        ref_xyz = raw_ref_xyz if applied_voxel is None else _voxel_downsample(raw_ref_xyz, applied_voxel)
                        ref_tree = cKDTree(ref_xyz)
                        _REF_CLOUD_CACHE[solo_cache_key] = (ref_xyz, ref_tree, [])
                    else:
                        ref_xyz, ref_tree, _ = cached_ref
                    reach = getattr(ds, 'surface_reach_m', None)
                    dropped = 0.0
                    if reach is not None and len(est_xyz) > 0:
                        gt_tree = cKDTree(ds.groundtruth().p)
                        near = gt_tree.query(est_xyz, workers=-1)[0] <= float(reach)
                        dropped = float(1.0 - near.mean())
                        est_eval = est_xyz[near]
                        near_ref = gt_tree.query(ref_xyz, workers=-1)[0] <= float(reach)
                        ref_eval = ref_xyz[near_ref] if np.any(near_ref) else ref_xyz
                    else:
                        est_eval, ref_eval = est_xyz, ref_xyz
                    if len(est_eval) > 0 and len(ref_eval) > 0:
                        acc = ref_tree.query(est_eval, workers=-1)[0]
                        comp = cKDTree(est_eval).query(ref_eval, workers=-1)[0]
                        th = {}
                        for t in thresholds:
                            p = float(np.mean(acc <= t))
                            r = float(np.mean(comp <= t))
                            th[f'{t:.2f}'] = {'precision': p, 'recall': r, 'f1': float(2.0 * p * r / max(p + r, 1e-30))}
                        surfaces[aid] = {
                            'accuracy_mean_m': float(np.mean(acc)),
                            'completeness_mean_m': float(np.mean(comp)),
                            'chamfer_mean_m': float(0.5 * (np.mean(acc) + np.mean(comp))),
                            'dropped_point_ratio': dropped,
                            'coverage_20cm': th['0.20']['recall'],
                            'thresholds': th,
                        }
            else:
                local_ates[aid] = {'position_m': None, 'rmse_m': None, 'orientation_deg': None, 'reason': 'insufficient_matched_poses'}

    valid_pos = [v['position_m'] for v in local_ates.values() if v.get('position_m') is not None]
    return {
        'session_id': spec.session_id,
        'variant': 'S',
        'single_agent_local_ate': local_ates,
        'solo_ate_mean_m': float(np.mean(valid_pos)) if valid_pos else None,
        'per_agent_surface': surfaces,
    }


def score_session(
    session_out: Path,
    data_root: Path,
    session_path: Path | None = None,
    thresholds: tuple[float, ...] = THRESHOLDS_M,
    reference_manifest: Path | None = None,
    reference_voxel_m: float | None = None,
    expected_agents: list[str] | None = None,
    negative_session: bool = False,
    reg_max_cross_ate_m: float = DEFAULT_REG_MAX_CROSS_ATE_M,
    reg_max_cross_ori_deg: float = DEFAULT_REG_MAX_CROSS_ORI_DEG,
    fixed_transform_from: Path | None = None,
    common_timestamps_by_agent: dict[str, set[float]] | None = None,
) -> dict:
    session_out = Path(session_out).resolve()
    data_root = Path(data_root).resolve()
    report_path = session_out / 'report.json'
    if not report_path.is_file():
        raise FileNotFoundError(f'Missing {report_path}')
    report = json.loads(report_path.read_text(encoding='utf-8'))

    ref_manifest = load_reference_manifest(reference_manifest) if reference_manifest is not None else None
    fixed_T_ref_G = None
    if fixed_transform_from is not None:
        fixed_payload = json.loads(Path(fixed_transform_from).read_text(encoding='utf-8'))
        if fixed_payload.get('T_ref_G') is not None:
            fixed_T_ref_G = _validate_se3_matrix(fixed_payload['T_ref_G'], 'fixed_transform_from T_ref_G')

    artifacts = _discover_artifacts(session_out, report, session_path)
    ref_id = report.get('reference_agent_id')
    agents_meta = report.get('agents') or {}
    expected_list = list(expected_agents) if expected_agents else sorted(agents_meta)

    local_ates = {}
    post_fusion_solo = {}
    matched = {}
    datasets = {}
    agent_metas = {}
    ref_frames_seen = {}
    common_tf_by_agent: dict[str, np.ndarray | None] = {}
    excluded_gt_agents = []

    for aid in sorted(agents_meta):
        info = agents_meta[aid]
        art = artifacts.get(aid)
        if art is None or not (art / 'run.json').is_file():
            excluded_gt_agents.append({'agent_id': aid, 'reason': 'missing_artifact'})
            continue
        meta = json.loads((art / 'run.json').read_text(encoding='utf-8'))
        agent_metas[aid] = meta
        ds = _load_agent_dataset(meta, data_root)
        if ds is None:
            excluded_gt_agents.append({'agent_id': aid, 'reason': 'missing_groundtruth'})
            continue
        datasets[aid] = ds
        t_start = float(meta.get('interval_start', 0.0))

        # Determine common_frame transform for this agent.
        if ref_manifest is not None:
            if aid in ref_manifest['by_agent']:
                common_tf_by_agent[aid] = ref_manifest['by_agent'][aid]['T_common_ref']
            else:
                common_tf_by_agent[aid] = None
                excluded_gt_agents.append({'agent_id': aid, 'reason': 'missing_in_reference_manifest'})
        else:
            frame_id, _ = _default_ref_frame_id(ds, meta)
            ref_frames_seen[aid] = frame_id
            common_tf_by_agent[aid] = np.eye(4, dtype=float)

        local_tum = _pick_local_tum(art)
        if local_tum is not None:
            rows = metrics.read_trajectory(local_tum)
            base_ate = metrics.ate(ds, rows, t_start)
            ep_l, rp_l, _ori_l, _t_l, n_st_l = metrics.matched_points(ds, rows, t_start)
            if ep_l is not None:
                rot_l, trans_l, _ = metrics.se3_align(ep_l, rp_l)
                errs_l = np.linalg.norm(rot_l @ ep_l + trans_l - rp_l, axis=0)
                base_ate.update(_err_summary(errs_l))
                base_ate['match_ratio'] = float(ep_l.shape[1] / max(n_st_l, 1))
            local_ates[aid] = base_ate

        if not info.get('registered'):
            continue
        global_tum = session_out / 'global_trajectories' / f'{aid}.tum'
        if not global_tum.is_file():
            excluded_gt_agents.append({'agent_id': aid, 'reason': 'missing_global_trajectory'})
            continue
        rows = metrics.read_trajectory(global_tum)
        est_p, ref_p, orientations, times, n_states = metrics.matched_points(ds, rows, t_start)
        if est_p is None:
            excluded_gt_agents.append({'agent_id': aid, 'reason': 'insufficient_matched_poses'})
            continue

        if common_timestamps_by_agent is not None and aid in common_timestamps_by_agent:
            allowed_t = common_timestamps_by_agent[aid]
            keep_mask = np.array([round(float(t), 6) in allowed_t for t in times], dtype=bool)
            if int(keep_mask.sum()) < metrics.MIN_MATCHED_POSES:
                excluded_gt_agents.append({'agent_id': aid, 'reason': 'insufficient_common_timestamps'})
                continue
            est_p = est_p[:, keep_mask]
            ref_p = ref_p[:, keep_mask]
            est_q = [orientations[0][i] for i in np.flatnonzero(keep_mask)]
            ref_r = orientations[1][keep_mask]
            orientations = (est_q, ref_r)
            times = [times[i] for i in np.flatnonzero(keep_mask)]

        T_c_ref = common_tf_by_agent.get(aid)
        if T_c_ref is not None:
            R_c = T_c_ref[:3, :3]
            t_c = T_c_ref[:3, 3:4]
            ref_p_common = R_c @ ref_p + t_c
            ref_r_common = np.einsum('ij,njk->nik', R_c, orientations[1])
            orientations_common = (orientations[0], ref_r_common)
        else:
            ref_p_common = ref_p
            orientations_common = orientations

        # Independent post-fusion solo SE(3) ATE.
        solo_rot, solo_trans, _ = metrics.se3_align(est_p, ref_p_common)
        solo_summary, _ = _summarize_matched_agent(
            {
                'est_p': est_p,
                'ref_p': ref_p_common,
                'orientations': orientations_common,
                'n_states': n_states,
                'orientation_reliable': bool(ds.groundtruth().orientation_reliable),
            },
            solo_rot,
            solo_trans,
        )
        post_fusion_solo[aid] = solo_summary

        matched[aid] = {
            'ds': ds,
            'est_p': est_p,
            'ref_p': ref_p_common,
            'orientations': orientations_common,
            'orientation_reliable': bool(ds.groundtruth().orientation_reliable),
            'times': [round(float(t), 6) for t in times],
            'n_states': n_states,
            'has_common_frame': T_c_ref is not None,
        }

    distinct_frames = set(ref_frames_seen.values())
    missing_inter_ref = (ref_manifest is None) and (len(distinct_frames) > 1) and (not negative_session)

    # Joint Multi-Agent ATE under a single shared rigid SE(3) alignment T_ref_G.
    matched_common = {aid: m for aid, m in matched.items() if m['has_common_frame']}
    T_ref_G = None
    joint_block: dict
    if missing_inter_ref:
        joint_block = {
            'status': 'unavailable',
            'reason': 'missing_inter_reference_transform',
            'partial_registration': int(report.get('registered_agent_count', 0)) < len(expected_list),
            'overall': None,
            'agent_mean': None,
            'agents': {},
            'included_agents': [],
            'excluded_agents': excluded_gt_agents,
        }
    elif not matched_common:
        joint_block = {
            'status': 'unavailable',
            'reason': 'no_registered_agents_with_groundtruth',
            'partial_registration': int(report.get('registered_agent_count', 0)) < len(expected_list),
            'overall': None,
            'agent_mean': None,
            'agents': {},
            'included_agents': [],
            'excluded_agents': excluded_gt_agents,
        }
    else:
        if fixed_T_ref_G is not None:
            joint_rot = fixed_T_ref_G[:3, :3]
            joint_trans = fixed_T_ref_G[:3, 3:4]
            T_ref_G = fixed_T_ref_G
            align_source = 'fixed_external'
        else:
            all_est = np.hstack([matched_common[aid]['est_p'] for aid in sorted(matched_common)])
            all_ref = np.hstack([matched_common[aid]['ref_p'] for aid in sorted(matched_common)])
            joint_rot, joint_trans, _ = metrics.se3_align(all_est, all_ref)
            T_ref_G = np.eye(4, dtype=float)
            T_ref_G[:3, :3] = joint_rot
            T_ref_G[:3, 3] = joint_trans.reshape(3)
            align_source = 'joint_se3'

        joint_per_agent = {}
        all_pos_errs = []
        all_ori_errs = []
        for aid in sorted(matched_common):
            m = matched_common[aid]
            summary, pos_errs = _summarize_matched_agent(m, joint_rot, joint_trans)
            all_pos_errs.append(pos_errs)
            if summary['orientation_rmse_deg'] is not None:
                all_ori_errs.extend(_orientation_errors_deg(joint_rot, *m['orientations']))
            joint_per_agent[aid] = summary

        joint_all_errs = np.concatenate(all_pos_errs)
        joint_overall = _err_summary(joint_all_errs)
        joint_overall['n_matched'] = int(len(joint_all_errs))
        joint_overall['n_states'] = int(sum(m['n_states'] for m in matched_common.values()))
        joint_overall['match_ratio'] = float(joint_overall['n_matched'] / max(joint_overall['n_states'], 1))
        joint_overall['orientation_rmse_deg'] = (
            float(np.sqrt(np.mean(np.square(all_ori_errs)))) if all_ori_errs else None
        )
        agent_rmses = [v['rmse_m'] for v in joint_per_agent.values()]
        agent_oris = [v['orientation_rmse_deg'] for v in joint_per_agent.values() if v['orientation_rmse_deg'] is not None]
        partial = int(report.get('registered_agent_count', 0)) < len(expected_list)
        joint_block = {
            'status': 'partial' if partial else 'available',
            'reason': 'partial_registration' if partial else None,
            'alignment_source': align_source,
            'partial_registration': partial,
            'overall': joint_overall,
            'agent_mean': {
                'rmse_m': float(np.mean(agent_rmses)) if agent_rmses else None,
                'orientation_rmse_deg': float(np.mean(agent_oris)) if agent_oris else None,
            },
            'agents': joint_per_agent,
            'included_agents': sorted(matched_common),
            'excluded_agents': excluded_gt_agents,
        }

    # Cross-agent alignment error: fit T_ref_G on reference agent ONLY, evaluate remaining agents.
    cross_agent: dict
    if missing_inter_ref:
        cross_agent = {
            'status': 'unavailable',
            'reason': 'missing_inter_reference_transform',
            'reference_agent_id': ref_id,
            'agents': {},
            'non_reference_pooled': None,
            'non_reference_agent_mean': None,
        }
    elif ref_id not in matched_common:
        cross_agent = {
            'status': 'unavailable',
            'reason': 'reference_agent_missing_gt',
            'reference_agent_id': ref_id,
            'agents': {},
            'non_reference_pooled': None,
            'non_reference_agent_mean': None,
        }
    else:
        rm = matched_common[ref_id]
        ref_rot, ref_trans, _ = metrics.se3_align(rm['est_p'], rm['ref_p'])
        cross_per_agent = {}
        nonref_errs = []
        nonref_oris = []
        for aid in sorted(matched_common):
            m = matched_common[aid]
            entry, pos_errs = _summarize_matched_agent(m, ref_rot, ref_trans)
            cross_per_agent[aid] = entry
            if aid != ref_id:
                nonref_errs.append(pos_errs)
                if entry['orientation_rmse_deg'] is not None:
                    nonref_oris.extend(_orientation_errors_deg(ref_rot, *m['orientations']))
        nonref_pooled = _err_summary(np.concatenate(nonref_errs)) if nonref_errs else None
        if nonref_pooled is not None:
            nonref_pooled['orientation_rmse_deg'] = (
                float(np.sqrt(np.mean(np.square(nonref_oris)))) if nonref_oris else None
            )
        nonref_rmses = [v['rmse_m'] for aid, v in cross_per_agent.items() if aid != ref_id]
        cross_agent = {
            'status': 'available',
            'reason': None,
            'reference_agent_id': ref_id,
            'agents': cross_per_agent,
            'non_reference_pooled': nonref_pooled,
            'non_reference_agent_mean': {
                'rmse_m': float(np.mean(nonref_rmses)) if nonref_rmses else None,
            },
        }

    # Registration accounting (connected vs correctly registered vs misregistered vs disconnected).
    connected_agents = sorted(aid for aid, info in agents_meta.items() if info.get('registered'))
    disconnected_agents = sorted(aid for aid in expected_list if not (agents_meta.get(aid) or {}).get('registered'))
    correctly_registered = []
    misregistered = []
    unknown_correctness = []
    for aid in connected_agents:
        if aid == ref_id:
            if aid in matched_common:
                correctly_registered.append(aid)
            else:
                unknown_correctness.append(aid)
            continue
        ca_entry = (cross_agent.get('agents') or {}).get(aid)
        if ca_entry is None or ca_entry.get('rmse_m') is None:
            unknown_correctness.append(aid)
            continue
        ate_ok = float(ca_entry['rmse_m']) <= float(reg_max_cross_ate_m)
        ori_val = ca_entry.get('orientation_rmse_deg')
        ori_ok = True if ori_val is None else (float(ori_val) <= float(reg_max_cross_ori_deg))
        if ate_ok and ori_ok:
            correctly_registered.append(aid)
        else:
            misregistered.append(aid)

    cs = report.get('constraints_summary') or {}
    accepted_count = int(cs.get('accepted', 0))
    false_merge_session = bool(negative_session and (len(connected_agents) > 1 or accepted_count > 0))
    if negative_session:
        reg_status = 'negative_false_merge' if false_merge_session else 'negative_clean'
        full_reg_success = not false_merge_session
    elif unknown_correctness and not misregistered and len(connected_agents) == len(expected_list):
        reg_status = 'insufficient_gt'
        full_reg_success = False
    elif misregistered:
        reg_status = 'misregistered'
        full_reg_success = False
    elif len(connected_agents) < len(expected_list):
        reg_status = 'partial_registration'
        full_reg_success = False
    else:
        reg_status = 'full_success'
        full_reg_success = (len(correctly_registered) == len(expected_list))

    registration_block = {
        'negative_session': bool(negative_session),
        'criteria': {
            'max_cross_ate_rmse_m': float(reg_max_cross_ate_m),
            'max_cross_ori_rmse_deg': float(reg_max_cross_ori_deg),
        },
        'expected_agents': expected_list,
        'expected_agent_count': len(expected_list),
        'connected_agents': connected_agents,
        'connected_agent_count': len(connected_agents),
        'correctly_registered_agents': correctly_registered,
        'correctly_registered_count': len(correctly_registered),
        'misregistered_agents': misregistered,
        'misregistered_count': len(misregistered),
        'disconnected_agents': disconnected_agents,
        'disconnected_count': len(disconnected_agents),
        'unknown_correctness_agents': unknown_correctness,
        'full_registration_success': bool(full_reg_success),
        'false_merge_session': bool(false_merge_session),
        'status': reg_status,
    }

    # Loop precision/recall against GT (never PCM decisions).
    if missing_inter_ref:
        loop_eval = {
            'status': 'unavailable',
            'reason': 'missing_inter_reference_transform',
            'negative_session': False,
            'label_source': None,
            'denominator_scope': None,
            'precision': None,
            'recall_on_verified_candidates': None,
            'f1_on_verified_candidates': None,
        }
    else:
        loop_eval = _evaluate_loops_against_gt(
            session_out, datasets, artifacts, common_tf_by_agent, negative_session=negative_session
        )

    # Global surface comparison in common_frame with fixed sampling/voxel/crop across variants.
    ply_path = session_out / 'global_map.ply'
    surface_eval: dict
    if missing_inter_ref:
        surface_eval = {
            'status': 'unavailable',
            'reason': 'missing_inter_reference_transform',
        }
    elif not ply_path.is_file():
        surface_eval = {
            'status': 'unavailable',
            'reason': 'missing_global_map_ply',
        }
    elif joint_block.get('status') == 'unavailable' or T_ref_G is None:
        surface_eval = {
            'status': 'unavailable',
            'reason': joint_block.get('reason') or 'missing_alignment',
        }
    else:
        voxel_m = float(
            reference_voxel_m
            if reference_voxel_m is not None
            else (ref_manifest['reference_voxel_m'] if ref_manifest is not None else DEFAULT_REFERENCE_VOXEL_M)
        )
        ref_sources = []
        seen_ref_keys = set()
        ref_cache_parts = []
        gt_tracks = []
        reach = None
        for aid in sorted(datasets):
            ds = datasets[aid]
            T_c_ref = common_tf_by_agent.get(aid)
            if T_c_ref is None:
                continue
            ds_reach = getattr(ds, 'surface_reach_m', None)
            if ds_reach is not None:
                reach = float(ds_reach) if reach is None else max(reach, float(ds_reach))
            gt_p = ds.groundtruth().p
            gt_tracks.append((gt_p @ T_c_ref[:3, :3].T) + T_c_ref[:3, 3].reshape(1, 3))

            if ref_manifest is not None and aid in ref_manifest['by_agent']:
                rmeta = ref_manifest['by_agent'][aid]
                r_ply = rmeta['ply_path']
                r_sha = rmeta['sha256']
                dedup_key = ('manifest', rmeta['reference_id'], r_sha, tuple(np.round(T_c_ref.ravel(), 6).tolist()))
            else:
                r_ply = getattr(ds, 'surface_path', ds.root / 'pointcloud0/data.ply')
                r_ply = Path(r_ply) if r_ply is not None and Path(r_ply).is_file() else None
                r_sha = _sha256_file(r_ply) if r_ply is not None else None
                dedup_key = ('auto', str(r_ply), r_sha, tuple(np.round(T_c_ref.ravel(), 6).tolist()))

            if r_ply is not None and dedup_key not in seen_ref_keys:
                seen_ref_keys.add(dedup_key)
                ref_cache_parts.append((dedup_key, r_ply, r_sha, T_c_ref))

        if not ref_cache_parts:
            surface_eval = {
                'status': 'unavailable',
                'reason': 'no_reference_surface',
            }
        else:
            applied_voxel = (
                None if (len(ref_cache_parts) == 1 and ref_manifest is None and reference_voxel_m is None)
                else voxel_m
            )
            full_cache_key = (tuple(d for d, _, _, _ in ref_cache_parts), applied_voxel)
            cached = _REF_CLOUD_CACHE.get(full_cache_key)
            if cached is None:
                ref_clouds = []
                ref_sources = []
                for _, r_ply, r_sha, T_c_ref in ref_cache_parts:
                    pts = read_ply(r_ply)
                    pts_common = (pts @ T_c_ref[:3, :3].T) + T_c_ref[:3, 3].reshape(1, 3)
                    ref_clouds.append(pts_common)
                    ref_sources.append({'path': str(r_ply), 'sha256': r_sha, 'points': int(len(pts_common))})
                ref_xyz = ref_clouds[0] if applied_voxel is None else _voxel_downsample(np.vstack(ref_clouds), applied_voxel)
                ref_tree = cKDTree(ref_xyz)
                _REF_CLOUD_CACHE[full_cache_key] = (ref_xyz, ref_tree, ref_sources)
            else:
                ref_xyz, ref_tree, ref_sources = cached

            est_xyz = read_ply(ply_path)
            est_aligned = est_xyz @ T_ref_G[:3, :3].T + T_ref_G[:3, 3].reshape(1, 3)
            combined_gt = np.vstack(gt_tracks) if gt_tracks else None

            beyond_reach = None
            dropped_ratio = 0.0
            if reach is not None and combined_gt is not None and len(est_aligned) > 0:
                near_est = cKDTree(combined_gt).query(est_aligned, workers=-1)[0] <= reach
                dropped_ratio = float(1.0 - near_est.mean())
                beyond_reach = {
                    'reach_m': reach,
                    'share_of_points_left_out': dropped_ratio,
                }
                est_eval = est_aligned[near_est]
                near_ref = cKDTree(combined_gt).query(ref_xyz, workers=-1)[0] <= reach
                ref_eval = ref_xyz[near_ref] if np.any(near_ref) else ref_xyz
            else:
                est_eval = est_aligned
                ref_eval = ref_xyz

            if len(est_eval) > 0 and len(ref_eval) > 0:
                acc = ref_tree.query(est_eval, workers=-1)[0]
                comp = cKDTree(est_eval).query(ref_eval, workers=-1)[0]
                thresh_scores = {}
                for t in thresholds:
                    p = float(np.mean(acc <= t))
                    r = float(np.mean(comp <= t))
                    thresh_scores[f'{t:.2f}'] = {
                        'precision': p,
                        'recall': r,
                        'f1': float(2.0 * p * r / max(p + r, 1e-30)),
                    }
                acc_sum = _surface_dist_summary(acc)
                comp_sum = _surface_dist_summary(comp)
                surface_eval = {
                    'status': 'partial' if registration_block['connected_agent_count'] < len(expected_list) else 'available',
                    'reason': 'partial_registration' if registration_block['connected_agent_count'] < len(expected_list) else None,
                    'reference_ply': ref_sources[0]['path'] if len(ref_sources) == 1 else f'{len(ref_sources)} merged references',
                    'reference_sources': ref_sources,
                    'reference_voxel_m': applied_voxel,
                    'reference_points_total': int(len(ref_xyz)),
                    'estimate_points': int(len(est_eval)),
                    'estimate_points_total': int(len(est_aligned)),
                    'reference_crop_points': int(len(ref_eval)),
                    'beyond_reach': beyond_reach,
                    'dropped_point_ratio': dropped_ratio,
                    'coverage_20cm': thresh_scores['0.20']['recall'] if '0.20' in thresh_scores else None,
                    'accuracy_mean_m': acc_sum['mean_m'],
                    'accuracy_median_m': acc_sum['median_m'],
                    'accuracy_p95_m': acc_sum['p95_m'],
                    'completeness_mean_m': comp_sum['mean_m'],
                    'completeness_median_m': comp_sum['median_m'],
                    'completeness_p95_m': comp_sum['p95_m'],
                    'chamfer_mean_m': float(0.5 * (acc_sum['mean_m'] + comp_sum['mean_m'])),
                    'thresholds': thresh_scores,
                }
            else:
                surface_eval = {
                    'status': 'unavailable',
                    'reason': 'no_points_within_reference_reach',
                    'reference_sources': ref_sources,
                    'estimate_points': int(len(est_eval)),
                    'estimate_points_total': int(len(est_aligned)),
                    'reference_crop_points': int(len(ref_eval)),
                    'dropped_point_ratio': dropped_ratio,
                }

    return {
        'session_id': report.get('session_id'),
        'session_out': str(session_out),
        'reference_agent_id': ref_id,
        'reference_manifest': (
            {'path': ref_manifest['path'], 'sha256': ref_manifest['sha256'], 'common_frame': ref_manifest['common_frame']}
            if ref_manifest is not None
            else None
        ),
        'constraints_summary': report.get('constraints_summary'),
        'T_ref_G': T_ref_G.tolist() if T_ref_G is not None else None,
        'registration': registration_block,
        'loop_evaluation': loop_eval,
        'single_agent_local_ate': local_ates,
        'post_fusion_solo_ate': post_fusion_solo,
        'joint_multi_agent_ate': joint_block,
        'cross_agent_alignment': cross_agent,
        'surface': surface_eval,
        'matched_timestamps': {aid: m['times'] for aid, m in matched_common.items()},
    }


def _fmt_float(val, fmt='.3f', suffix=''):
    if val is None:
        return 'N/A'
    return f'{float(val):{fmt}}{suffix}'


def _print_summary(res: dict) -> None:
    print(f"Session: {res['session_id']} ({res['session_out']})")
    reg = res.get('registration') or {}
    if reg:
        print(
            f"Registration ({reg.get('status')}): "
            f"connected={reg.get('connected_agent_count')}/{reg.get('expected_agent_count')} "
            f"correct={reg.get('correctly_registered_count')} misreg={reg.get('misregistered_count')} "
            f"disconn={reg.get('disconnected_count')}"
        )
    cs = res.get('constraints_summary') or {}
    if cs:
        reasons = cs.get('rejected_reasons')
        suffix = f' (reasons={reasons})' if reasons else ''
        print(f"Constraints: accepted={cs.get('accepted')} rejected={cs.get('rejected')}{suffix}")
    le = res.get('loop_evaluation') or {}
    if le.get('status') == 'available':
        print(
            f"Loops vs GT ({le.get('denominator_scope')}): "
            f"TP={le.get('tp')} FP={le.get('fp')} TN={le.get('tn')} FN={le.get('fn')} "
            f"P={_fmt_float(le.get('precision'))} R={_fmt_float(le.get('recall_on_verified_candidates'))}"
        )

    print('\nSingle-agent local ATE:')
    for aid, ate in sorted((res.get('single_agent_local_ate') or {}).items()):
        pos = ate.get('position_m')
        ori = ate.get('orientation_deg')
        if pos is not None:
            print(f"  {aid:12s}: pos={pos:.3f} m, ori={_fmt_float(ori, '.2f', ' deg')}")
        else:
            print(f"  {aid:12s}: N/A ({ate.get('reason')})")

    jma = res.get('joint_multi_agent_ate') or {}
    ov = jma.get('overall')
    print(f"\nJoint Multi-Agent ATE (status={jma.get('status')}):")
    if ov is None:
        print(f"  unavailable ({jma.get('reason')})")
    else:
        print(
            f"  {'ALL':12s}: rmse={_fmt_float(ov.get('rmse_m'))} m  med={_fmt_float(ov.get('median_m'))} m  "
            f"max={_fmt_float(ov.get('max_m'))} m  ori={_fmt_float(ov.get('orientation_rmse_deg'), '.2f', ' deg')}"
        )
        for aid, info in sorted((jma.get('agents') or {}).items()):
            print(
                f"  {aid:12s}: rmse={_fmt_float(info.get('rmse_m'))} m  med={_fmt_float(info.get('median_m'))} m  "
                f"max={_fmt_float(info.get('max_m'))} m  ori={_fmt_float(info.get('orientation_rmse_deg'), '.2f', ' deg')}"
            )

    ca = res.get('cross_agent_alignment') or {}
    if ca.get('status') in ('available', None) and ca.get('agents'):
        print(f"\nCross-Agent Alignment (fit T_ref_G on {ca.get('reference_agent_id')} only):")
        for aid, info in sorted(ca['agents'].items()):
            print(
                f"  {aid:12s}: rmse={_fmt_float(info.get('rmse_m'))} m  med={_fmt_float(info.get('median_m'))} m  "
                f"max={_fmt_float(info.get('max_m'))} m"
            )
    elif ca:
        print(f"\nCross-Agent Alignment: unavailable ({ca.get('reason')})")

    surf = res.get('surface') or {}
    if surf.get('status') in ('available', 'partial') and surf.get('thresholds'):
        print(
            f"\nGlobal Surface ({surf.get('estimate_points')} pts, status={surf.get('status')}): "
            f"acc_mean={_fmt_float(surf.get('accuracy_mean_m'))} m, "
            f"comp_mean={_fmt_float(surf.get('completeness_mean_m'))} m, "
            f"chamfer={_fmt_float(surf.get('chamfer_mean_m'))} m"
        )
        for t, s in surf['thresholds'].items():
            print(f"  @{t}m: P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}")
    elif surf:
        print(f"\nGlobal Surface: unavailable ({surf.get('reason')})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session_out', type=Path, help='Fused multi-agent output directory')
    parser.add_argument('--data', type=Path, default=ROOT / 'data', help='Dataset root directory')
    parser.add_argument('--session', type=Path, default=None, help='Path to session.yaml (auto-detected if omitted)')
    parser.add_argument('--out', type=Path, default=None, help='Output JSON path (default SESSION_OUT/evaluation.json)')
    parser.add_argument('--reference-manifest', type=Path, default=None, help='Optional multi-reference YAML/JSON manifest (scorer-only)')
    parser.add_argument('--reference-voxel-m', type=float, default=None, help='Fixed voxel size (m) when merging/downsampling reference clouds')
    parser.add_argument('--expected-agents', type=str, default=None, help='Comma-separated list of expected agent IDs')
    parser.add_argument('--negative', action='store_true', help='Mark session as negative (zero expected overlap)')
    parser.add_argument('--reg-max-cross-ate-m', type=float, default=DEFAULT_REG_MAX_CROSS_ATE_M)
    parser.add_argument('--reg-max-cross-ori-deg', type=float, default=DEFAULT_REG_MAX_CROSS_ORI_DEG)
    parser.add_argument('--fixed-transform-from', type=Path, default=None, help='Reuse T_ref_G from an existing evaluation.json')
    args = parser.parse_args(argv)

    expected = [s.strip() for s in args.expected_agents.split(',') if s.strip()] if args.expected_agents else None
    result = score_session(
        args.session_out,
        args.data,
        session_path=args.session,
        reference_manifest=args.reference_manifest,
        reference_voxel_m=args.reference_voxel_m,
        expected_agents=expected,
        negative_session=args.negative,
        reg_max_cross_ate_m=args.reg_max_cross_ate_m,
        reg_max_cross_ori_deg=args.reg_max_cross_ori_deg,
        fixed_transform_from=args.fixed_transform_from,
    )
    out_path = args.out or (args.session_out / 'evaluation.json')
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    _print_summary(result)
    print(f'\nWrote {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
