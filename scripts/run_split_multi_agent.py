#!/usr/bin/env python3
"""Split a recorded sequence into two overlapping agents, run ACCORD on each, and fuse them."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

DATASET_CHOICES = (
    'euroc',
    'ori',
    'custom',
    'tumvi',
    'hilti',
    'realsense',
    'spires',
    'iphone',
    'rig_android',
    'rig_iphone',
)


def compute_split_intervals(total_duration_s, overlap_s=30.0):
    """Return ``((start1, seconds1), (start2, seconds2))`` offsets for a two-agent split."""
    total = float(total_duration_s)
    overlap = float(overlap_s)
    if total <= 0.0:
        raise ValueError(f'total_duration_s must be positive, got {total}')
    if overlap < 0.0:
        raise ValueError(f'overlap_s must be non-negative, got {overlap}')
    eff_overlap = min(overlap, 0.4 * total) if overlap > 0.0 else 0.0
    mid = total / 2.0
    start1, seconds1 = 0.0, mid + eff_overlap / 2.0
    start2 = mid - eff_overlap / 2.0
    seconds2 = total - start2
    return (start1, seconds1), (start2, seconds2)


def write_split_session_yaml(path, session_id, agent1_dir_name='robot_01', agent2_dir_name='robot_02'):
    """Write an ``accord.multi_agent`` v1 session manifest for the two split runs."""
    payload = {
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': session_id,
        'reference_agent_id': 'robot_01',
        'agents': [
            {
                'agent_id': 'robot_01',
                'run_id': 'run_r1',
                'artifact': agent1_dir_name,
                'coordinate_frame': 'odom_robot_01',
                'time_unit': 'ns',
                'length_unit': 'm',
                'handedness': 'right',
            },
            {
                'agent_id': 'robot_02',
                'run_id': 'run_r2',
                'artifact': agent2_dir_name,
                'coordinate_frame': 'odom_robot_02',
                'time_unit': 'ns',
                'length_unit': 'm',
                'handedness': 'right',
            },
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
    return path


def build_run_command(agent_id, run_id, session_id, dataset, data_root, sequence, out_dir, start_offset, seconds, args):
    cmd = [
        sys.executable,
        str(ROOT / 'scripts' / 'run.py'),
        '--dataset', dataset,
        '--data', str(data_root),
        '--sequence', sequence,
        '--out', str(out_dir),
        '--config', str(args.config),
        '--rate', str(args.rate),
        '--seed', str(args.seed),
        '--start-offset', f'{start_offset:.6f}',
        '--seconds', f'{seconds:.6f}',
        '--agent-id', agent_id,
        '--run-id', run_id,
        '--session-id', session_id,
    ]
    if args.weights:
        cmd.extend(['--weights', str(args.weights)])
    for item in args.set:
        cmd.extend(['--set', item])
    return cmd


def build_fuse_command(session_yaml, fused_out, args):
    cmd = [
        sys.executable,
        str(ROOT / 'scripts' / 'fuse_session.py'),
        '--session', str(session_yaml),
        '--out', str(fused_out),
        '--mode', args.mode,
        '--dof', str(args.dof),
    ]
    if not args.no_revisit:
        cmd.append('--revisit')
    return cmd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASET_CHOICES)
    p.add_argument('--sequence', required=True, help='sequence name (e.g., vio13 or V1_01_easy)')
    p.add_argument('--data', type=Path, help='dataset root (default: data/<dataset>)')
    p.add_argument('--out', type=Path, required=True, help='output directory for split runs, session.yaml, and fused/')
    p.add_argument('--overlap', type=float, default=30.0, help='overlap duration in seconds (default: 30.0)')
    p.add_argument('--config', type=Path, default=ROOT / 'config' / 'accord.yaml')
    p.add_argument('--weights', type=str, help='optional Depth Anything 3 weights directory')
    p.add_argument('--rate', type=float, default=1.0, help='replay rate multiplier (default: 1.0)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mode', default='auto', choices=('auto', 'hybrid', 'prior'))
    p.add_argument('--dof', type=int, default=7, choices=(5, 7))
    p.add_argument('--no-revisit', action='store_true', help='disable cross-agent revisit depth correction')
    p.add_argument('--set', action='append', default=[], metavar='a.b=VALUE', help='forwarded to scripts/run.py')
    p.add_argument('--dry-run', action='store_true', help='print split intervals and commands without executing')
    return p.parse_args(argv)


def main(argv=None):
    from accord.datasets import open_dataset
    from accord.replay import interval

    args = parse_args(argv)
    data_root = (args.data or (ROOT / 'data' / args.dataset)).resolve()
    out_dir = args.out.resolve()
    if not args.dry_run and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'output directory already exists and is non-empty: {out_dir}')

    try:
        ds = open_dataset(args.dataset, data_root, args.sequence)
    except FileNotFoundError as exc:
        if args.dataset in ('rig_iphone', 'rig_android'):
            raise FileNotFoundError(
                f'{exc}\nLink the Phone Rig dataset first with: make phone_rig RELEASE=/path/to/phone_rig_dataset'
            ) from exc
        raise

    start, end = interval(ds)
    total_duration = end - start
    (s1, sec1), (s2, sec2) = compute_split_intervals(total_duration, overlap_s=args.overlap)
    session_id = f'{args.dataset}_{args.sequence}_split'

    run1_dir = out_dir / 'robot_01'
    run2_dir = out_dir / 'robot_02'
    session_yaml = out_dir / 'session.yaml'
    fused_dir = out_dir / 'fused'

    cmd1 = build_run_command('robot_01', 'run_r1', session_id, args.dataset, data_root, args.sequence, run1_dir, s1, sec1, args)
    cmd2 = build_run_command('robot_02', 'run_r2', session_id, args.dataset, data_root, args.sequence, run2_dir, s2, sec2, args)
    cmd_fuse = build_fuse_command(session_yaml, fused_dir, args)

    print(
        f'Sequence {args.dataset}/{args.sequence}: duration={total_duration:.2f}s | '
        f'robot_01=[{s1:.2f}s, {s1 + sec1:.2f}s] | robot_02=[{s2:.2f}s, {s2 + sec2:.2f}s]',
        flush=True,
    )
    if args.dry_run:
        print('Dry run commands:')
        print('  1.', ' '.join(cmd1))
        print('  2.', ' '.join(cmd2))
        print('  3. write', session_yaml)
        print('  4.', ' '.join(cmd_fuse))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd1, check=True)
    subprocess.run(cmd2, check=True)
    write_split_session_yaml(session_yaml, session_id)
    subprocess.run(cmd_fuse, check=True)
    print(f'Completed split multi-agent fusion -> {fused_dir}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'Accord split runner stopped: {exc}', file=sys.stderr)
        raise SystemExit(2)
