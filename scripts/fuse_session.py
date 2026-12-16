#!/usr/bin/env python3
"""Fuse two or more completed ACCORD runs according to a multi-agent session manifest."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main(argv=None):
    from accord.multi_agent.fusion import QualityGateError, fuse_session

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True, help='path to multi-agent session YAML or JSON manifest')
    p.add_argument('--out', type=Path, required=True, help='new session output directory')
    p.add_argument('--mode', default='hybrid', choices=('prior', 'auto', 'hybrid'))
    p.add_argument('--revisit', action='store_true', help='run cross-agent revisit depth agreement correction')
    p.add_argument('--voxel-m', type=float, help='override fused voxel size in metres')
    p.add_argument('--pixel-step', type=int, help='override pixel sampling step')
    p.add_argument('--dof', type=int, default=5, choices=(5, 7), help='global graph optimization DoF (5 or 7)')
    p.add_argument('--no-legacy', action='store_true', help='require manifest.json on every agent run')
    p.add_argument('--max-depth-m', type=float, default=None, help='optional max depth threshold for fused surface points')
    p.add_argument('--gravity-prior-deg', type=float, default=2.0, help='gravity alignment prior sigma in degrees (dof=7)')
    a = p.parse_args(argv)

    cfg = {'gravity_prior_deg': a.gravity_prior_deg}
    if a.max_depth_m is not None:
        cfg['fuse_depth_max_m'] = float(a.max_depth_m)

    try:
        report = fuse_session(
            a.session,
            a.out,
            mode=a.mode,
            revisit_correction=a.revisit,
            voxel_m=a.voxel_m,
            pixel_step=a.pixel_step,
            dof=a.dof,
            allow_legacy=not a.no_legacy,
            strict=True,
            cfg=cfg,
        )
    except QualityGateError as exc:
        print(f'Fusion quality gate failed: {exc}', file=sys.stderr)
        return 2
    print(
        f"Fused session {report['session_id']}: "
        f"{report['registered_agent_count']}/{report['agent_count']} agents registered, "
        f"{report['fused_points']} points -> {a.out}"
    )
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f'Accord fuse stopped: {exc}', file=sys.stderr)
        raise SystemExit(2)
