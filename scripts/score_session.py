#!/usr/bin/env python3
"""Evaluate a fused multi-agent session against dataset ground truth."""
from __future__ import annotations

import argparse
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
from accord.mapper.fusion import read_ply

THRESHOLDS_M = (0.05, 0.10, 0.20, 0.50)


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


def score_session(
    session_out: Path,
    data_root: Path,
    session_path: Path | None = None,
    thresholds: tuple[float, ...] = THRESHOLDS_M,
) -> dict:
    session_out = session_out.resolve()
    report_path = session_out / 'report.json'
    if not report_path.is_file():
        raise FileNotFoundError(f'Missing {report_path}')
    report = json.loads(report_path.read_text(encoding='utf-8'))

    artifacts = _discover_artifacts(session_out, report, session_path)
    ref_id = report.get('reference_agent_id')
    agents_meta = report.get('agents') or {}

    local_ates = {}
    matched = {}
    datasets = {}

    for aid in sorted(agents_meta):
        info = agents_meta[aid]
        art = artifacts.get(aid)
        if art is None or not (art / 'run.json').is_file():
            continue
        meta = json.loads((art / 'run.json').read_text(encoding='utf-8'))
        ds_root = data_root / meta['dataset'] if (data_root / meta['dataset']).is_dir() else data_root
        ds = open_dataset(meta['dataset'], ds_root, meta['sequence'])
        datasets[aid] = ds
        t_start = float(meta.get('interval_start', 0.0))

        local_tum = _pick_local_tum(art)
        if local_tum is not None:
            local_ates[aid] = metrics.ate(ds, metrics.read_trajectory(local_tum), t_start)

        if not info.get('registered'):
            continue
        global_tum = session_out / 'global_trajectories' / f'{aid}.tum'
        if not global_tum.is_file():
            continue
        rows = metrics.read_trajectory(global_tum)
        est_p, ref_p, orientations, _times, n_states = metrics.matched_points(ds, rows, t_start)
        if est_p is not None:
            matched[aid] = {
                'ds': ds,
                'est_p': est_p,
                'ref_p': ref_p,
                'orientations': orientations,
                'n_states': n_states,
            }

    if not matched:
        raise RuntimeError(f'No registered agents with matched groundtruth in {session_out}')

    # Joint Multi-Agent ATE under a single shared rigid SE(3) alignment T_ref_G.
    all_est = np.hstack([matched[aid]['est_p'] for aid in sorted(matched)])
    all_ref = np.hstack([matched[aid]['ref_p'] for aid in sorted(matched)])
    joint_rot, joint_trans, _ = metrics.se3_align(all_est, all_ref)
    T_ref_G = np.eye(4)
    T_ref_G[:3, :3] = joint_rot
    T_ref_G[:3, 3] = joint_trans.reshape(3)

    joint_per_agent = {}
    all_pos_errs = []
    all_ori_errs = []
    for aid in sorted(matched):
        m = matched[aid]
        pos_errs = np.linalg.norm(joint_rot @ m['est_p'] + joint_trans - m['ref_p'], axis=0)
        all_pos_errs.append(pos_errs)
        summary = _err_summary(pos_errs)
        summary['n_matched'] = int(m['est_p'].shape[1])
        summary['n_states'] = int(m['n_states'])
        if m['ds'].groundtruth().orientation_reliable:
            ori = _orientation_errors_deg(joint_rot, *m['orientations'])
            all_ori_errs.extend(ori)
            summary['orientation_rmse_deg'] = float(np.sqrt(np.mean(np.square(ori))))
        else:
            summary['orientation_rmse_deg'] = None
        joint_per_agent[aid] = summary

    joint_all_errs = np.concatenate(all_pos_errs)
    joint_overall = _err_summary(joint_all_errs)
    joint_overall['n_matched'] = int(len(joint_all_errs))
    joint_overall['orientation_rmse_deg'] = (
        float(np.sqrt(np.mean(np.square(all_ori_errs)))) if all_ori_errs else None
    )

    # Cross-agent alignment error: fit T_ref_G on reference agent ONLY, evaluate remaining agents.
    cross_agent = None
    if ref_id in matched:
        rm = matched[ref_id]
        ref_rot, ref_trans, _ = metrics.se3_align(rm['est_p'], rm['ref_p'])
        cross_per_agent = {}
        for aid in sorted(matched):
            m = matched[aid]
            pos_errs = np.linalg.norm(ref_rot @ m['est_p'] + ref_trans - m['ref_p'], axis=0)
            entry = _err_summary(pos_errs)
            entry['n_matched'] = int(m['est_p'].shape[1])
            if m['ds'].groundtruth().orientation_reliable:
                ori = _orientation_errors_deg(ref_rot, *m['orientations'])
                entry['orientation_rmse_deg'] = float(np.sqrt(np.mean(np.square(ori))))
            else:
                entry['orientation_rmse_deg'] = None
            cross_per_agent[aid] = entry
        cross_agent = {
            'reference_agent_id': ref_id,
            'agents': cross_per_agent,
        }

    # Global surface comparison against reference surface if present.
    surface_eval = None
    ply_path = session_out / 'global_map.ply'
    ref_surface = None
    reach = None
    gt_tracks = []
    for ds in datasets.values():
        cand_surf = getattr(ds, 'surface_path', ds.root / 'pointcloud0/data.ply')
        if ref_surface is None and cand_surf is not None and Path(cand_surf).is_file():
            ref_surface = Path(cand_surf)
        ds_reach = getattr(ds, 'surface_reach_m', None)
        if ds_reach is not None:
            reach = float(ds_reach) if reach is None else max(reach, float(ds_reach))
        gt_tracks.append(ds.groundtruth().p)

    if ply_path.is_file() and ref_surface is not None:
        est_xyz = read_ply(ply_path)
        est_aligned = est_xyz @ joint_rot.T + joint_trans.reshape(1, 3)
        ref_xyz = read_ply(ref_surface)
        combined_gt = np.vstack(gt_tracks) if gt_tracks else None

        beyond_reach = None
        if reach is not None and combined_gt is not None and len(est_aligned) > 0:
            near_est = cKDTree(combined_gt).query(est_aligned, workers=-1)[0] <= reach
            beyond_reach = {
                'reach_m': reach,
                'share_of_points_left_out': float(1.0 - near_est.mean()),
            }
            est_eval = est_aligned[near_est]
            near_ref = cKDTree(combined_gt).query(ref_xyz, workers=-1)[0] <= reach
            ref_eval = ref_xyz[near_ref] if np.any(near_ref) else ref_xyz
        else:
            est_eval = est_aligned
            ref_eval = ref_xyz

        if len(est_eval) > 0 and len(ref_eval) > 0:
            acc = cKDTree(ref_xyz).query(est_eval, workers=-1)[0]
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
            surface_eval = {
                'reference_ply': str(ref_surface),
                'estimate_points': int(len(est_eval)),
                'reference_crop_points': int(len(ref_eval)),
                'beyond_reach': beyond_reach,
                'accuracy_mean_m': float(np.mean(acc)),
                'accuracy_median_m': float(np.median(acc)),
                'completeness_mean_m': float(np.mean(comp)),
                'completeness_median_m': float(np.median(comp)),
                'chamfer_mean_m': float(0.5 * (np.mean(acc) + np.mean(comp))),
                'thresholds': thresh_scores,
            }

    return {
        'session_id': report.get('session_id'),
        'session_out': str(session_out),
        'reference_agent_id': ref_id,
        'constraints_summary': report.get('constraints_summary'),
        'T_ref_G': T_ref_G.tolist(),
        'single_agent_local_ate': local_ates,
        'joint_multi_agent_ate': {
            'overall': joint_overall,
            'agents': joint_per_agent,
        },
        'cross_agent_alignment': cross_agent,
        'surface': surface_eval,
    }


def _print_summary(res: dict) -> None:
    print(f"Session: {res['session_id']} ({res['session_out']})")
    cs = res.get('constraints_summary') or {}
    if cs:
        reasons = cs.get('rejected_reasons')
        suffix = f' (reasons={reasons})' if reasons else ''
        print(f"Constraints: accepted={cs.get('accepted')} rejected={cs.get('rejected')}{suffix}")
    print('\nSingle-agent local ATE:')
    for aid, ate in sorted((res.get('single_agent_local_ate') or {}).items()):
        pos = ate.get('position_m')
        ori = ate.get('orientation_deg')
        print(f"  {aid:12s}: pos={pos:.3f} m, ori={ori:.2f} deg" if pos is not None else f"  {aid:12s}: N/A")

    jma = res['joint_multi_agent_ate']
    ov = jma['overall']
    print('\nJoint Multi-Agent ATE (one shared rigid T_ref_G):')
    print(
        f"  {'ALL':12s}: rmse={ov['rmse_m']:.3f} m  med={ov['median_m']:.3f} m  "
        f"max={ov['max_m']:.3f} m  ori={ov['orientation_rmse_deg']:.2f} deg"
    )
    for aid, info in sorted(jma['agents'].items()):
        print(
            f"  {aid:12s}: rmse={info['rmse_m']:.3f} m  med={info['median_m']:.3f} m  "
            f"max={info['max_m']:.3f} m  ori={info['orientation_rmse_deg']:.2f} deg"
        )

    ca = res.get('cross_agent_alignment')
    if ca:
        print(f"\nCross-Agent Alignment (fit T_ref_G on {ca['reference_agent_id']} only):")
        for aid, info in sorted(ca['agents'].items()):
            print(
                f"  {aid:12s}: rmse={info['rmse_m']:.3f} m  med={info['median_m']:.3f} m  "
                f"max={info['max_m']:.3f} m"
            )

    surf = res.get('surface')
    if surf:
        print(
            f"\nGlobal Surface ({surf['estimate_points']} pts): "
            f"acc_mean={surf['accuracy_mean_m']:.3f} m, comp_mean={surf['completeness_mean_m']:.3f} m, "
            f"chamfer={surf['chamfer_mean_m']:.3f} m"
        )
        for t, s in surf['thresholds'].items():
            print(f"  @{t}m: P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session_out', type=Path, help='Fused multi-agent output directory')
    parser.add_argument('--data', type=Path, default=ROOT / 'data', help='Dataset root directory')
    parser.add_argument('--session', type=Path, default=None, help='Path to session.yaml (auto-detected if omitted)')
    parser.add_argument('--out', type=Path, default=None, help='Output JSON path (default SESSION_OUT/evaluation.json)')
    args = parser.parse_args(argv)

    result = score_session(args.session_out, args.data, session_path=args.session)
    out_path = args.out or (args.session_out / 'evaluation.json')
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    _print_summary(result)
    print(f'\nWrote {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
