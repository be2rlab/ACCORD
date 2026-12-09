#!/usr/bin/env python3
"""Visualize a fused multi-agent session in Rerun (serve web viewer or save .rrd)."""
import argparse
import json
from pathlib import Path
import signal
import socket
import sys
import time
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from accord.mapper.fusion import read_ply  # noqa: E402

AGENT_COLORS = (
    (0, 210, 255),
    (255, 150, 60),
    (110, 225, 125),
    (255, 95, 195),
    (250, 215, 75),
    (160, 140, 255),
)
PALETTE = {
    'dark': {'background': (13, 16, 21), 'inter_edge': (255, 70, 200), 'node': (235, 240, 245)},
    'light': {'background': (247, 248, 250), 'inter_edge': (210, 30, 150), 'node': (35, 40, 50)},
}


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def read_ply_xyzrgb(path):
    """Read xyz and optional RGB uint8 colors from a binary or ASCII PLY file."""
    path = Path(path)
    with path.open('rb') as stream:
        fields, count, fmt = [], None, None
        while True:
            line = stream.readline().decode('ascii', 'replace').strip()
            if not line:
                raise ValueError('Truncated PLY header')
            parts = line.split()
            if parts[0] == 'format':
                fmt = parts[1]
            elif parts[0] == 'element' and parts[1] == 'vertex':
                count = int(parts[2])
            elif parts[0] == 'property' and len(parts) == 3:
                fields.append((parts[2], parts[1]))
            elif parts[0] == 'end_header':
                break
        names = [n for n, _ in fields]
        if fmt == 'binary_little_endian' and names[:6] == ['x', 'y', 'z', 'red', 'green', 'blue']:
            dtype = np.dtype([
                ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
            ])
            data = np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype, count=count)
            xyz = np.column_stack([data['x'], data['y'], data['z']]).astype(np.float32)
            rgb = np.column_stack([data['red'], data['green'], data['blue']]).astype(np.uint8)
            return xyz, rgb
    xyz = read_ply(path).astype(np.float32)
    return xyz, np.full((len(xyz), 3), 200, dtype=np.uint8)


def session_card(session_dir):
    """Build a Markdown summary card from a fused session directory."""
    session_dir = Path(session_dir)
    report = _read_json(session_dir / 'report.json')
    if not report:
        return f'## AWAITING\n\nNo report.json under `{session_dir}`.'
    status = 'PASSED' if report.get('passed') else 'FAILED'
    rows = [
        ('Session', str(report.get('session_id', session_dir.name))),
        ('Status', status),
        ('Mode / DoF', f"{report.get('mode', '?')} · {report.get('dof', 5)}-DoF"),
        ('Agents registered', f"{report.get('registered_agent_count', 0)} of {report.get('agent_count', 0)}"),
        ('Reference gauge', str(report.get('gauge_node', 'none'))),
        ('Fused points', f"{int(report.get('fused_points', 0)):,}"),
    ]
    cs = report.get('constraints_summary') or {}
    rows.append((
        'Inter-agent constraints',
        f"{cs.get('accepted', 0)} accepted · {cs.get('rejected', 0)} rejected · {cs.get('candidates', 0)} candidates",
    ))
    residuals = report.get('residuals') or {}
    if residuals.get('translation_rmse_m') is not None:
        rows.append((
            'Registration RMSE',
            f"{100.0 * residuals['translation_rmse_m']:.2f} cm · {residuals.get('rotation_rmse_deg', 0.0):.2f} deg",
        ))
    graph = report.get('graph') or {}
    if graph:
        rows.append(('Global graph', f"{graph.get('active_nodes', graph.get('nodes', 0))} nodes · {graph.get('components', 0)} components"))

    agent_lines = []
    for aid, info in sorted((report.get('agents') or {}).items()):
        if info.get('registered'):
            agent_lines.append(f"- `{aid}`: registered (scale={info.get('scale', 1.0):.4f}, source={info.get('source')})")
        else:
            agent_lines.append(f"- `{aid}`: **unregistered** ({info.get('reason')})")

    table = '\n'.join(f'| {k} | {v} |' for k, v in rows)
    failures = report.get('quality_gate_failures') or []
    warn = ('\n\n> Quality gates failed: ' + '; '.join(failures)) if failures else ''
    return f"## {status} · {report.get('session_id', session_dir.name)}\n\n| | |\n|---|---|\n{table}\n\n### Agents\n" + '\n'.join(agent_lines) + warn


def load_session_scene(session_dir):
    """Load fused multi-agent trajectories, graph nodes, inter-agent constraints, and map cloud."""
    session_dir = Path(session_dir)
    report = _read_json(session_dir / 'report.json')
    agent_poses = _read_json(session_dir / 'agent_poses.json')
    constraints = _read_json(session_dir / 'constraints.json')
    global_index = _read_json(session_dir / 'global_map_index.json')

    trajectories = {}
    traj_dir = session_dir / 'global_trajectories'
    if traj_dir.is_dir():
        for tum in sorted(traj_dir.glob('*.tum')):
            arr = np.atleast_2d(np.loadtxt(tum)) if tum.read_text(encoding='utf-8').strip() else np.empty((0, 8))
            if len(arr):
                trajectories[tum.stem] = arr[:, 1:4].astype(np.float32)

    submap_positions = {}
    for gid, entry in (global_index.get('submaps') or {}).items():
        T = np.asarray(entry['T_G_submap'], float)
        submap_positions[gid] = T[:3, 3].astype(np.float32)

    inter_edges = []
    for item in constraints.get('accepted') or []:
        src, dst = item.get('source'), item.get('target')
        if src in submap_positions and dst in submap_positions:
            inter_edges.append([submap_positions[src], submap_positions[dst]])

    ply_path = session_dir / 'global_map.ply'
    xyz, rgb = read_ply_xyzrgb(ply_path) if ply_path.is_file() else (np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8))

    return {
        'report': report,
        'agent_poses': agent_poses,
        'constraints': constraints,
        'trajectories': trajectories,
        'submap_positions': submap_positions,
        'inter_edges': np.asarray(inter_edges, np.float32) if inter_edges else np.empty((0, 2, 3), np.float32),
        'xyz': xyz,
        'rgb': rgb,
    }


def log_session(rr, session_dir, theme='dark', point_radius=0.015):
    """Log a multi-agent session scene to Rerun."""
    palette = PALETTE[theme]
    scene = load_session_scene(session_dir)
    rr.log('session', rr.TextDocument(session_card(session_dir), media_type=rr.MediaType.MARKDOWN), static=True)

    for idx, (aid, pts) in enumerate(sorted(scene['trajectories'].items())):
        color = AGENT_COLORS[idx % len(AGENT_COLORS)]
        if len(pts) >= 2:
            rr.log(f'world/agents/{aid}/trajectory', rr.LineStrips3D([pts], colors=[color], radii=0.015), static=True)
        elif len(pts) == 1:
            rr.log(f'world/agents/{aid}/trajectory', rr.Points3D(pts, colors=[color], radii=0.03), static=True)

    if scene['submap_positions']:
        pos = np.stack([scene['submap_positions'][k] for k in sorted(scene['submap_positions'])])
        rr.log('world/graph/nodes', rr.Points3D(pos, colors=[palette['node']], radii=0.03), static=True)

    if len(scene['inter_edges']):
        rr.log('world/graph/inter_agent', rr.LineStrips3D(scene['inter_edges'], colors=[palette['inter_edge']], radii=0.012), static=True)

    if len(scene['xyz']):
        rr.log('world/global_map', rr.Points3D(scene['xyz'], colors=scene['rgb'], radii=float(point_radius)), static=True)
    return scene


def _port_free(port):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True, help='fused multi-agent session output directory')
    p.add_argument('--save', type=Path, help='write a .rrd file instead of serving the web viewer')
    p.add_argument('--web-port', type=int, default=9090)
    p.add_argument('--grpc-port', type=int, default=9876)
    p.add_argument('--theme', choices=tuple(PALETTE), default='dark')
    p.add_argument('--point-radius', type=float, default=0.015)
    p.add_argument('--memory-limit', default='2GB')
    a = p.parse_args(argv)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if not a.session.is_dir():
        p.error(f'{a.session} is not a session directory')
    if not a.save:
        for port in (a.web_port, a.grpc_port):
            if not _port_free(port):
                p.error(f'port {port} is taken: use --web-port/--grpc-port or --save')

    import rerun as rr
    import rerun.blueprint as rrb

    rr.init(f'Accord Session · {a.session.name}')
    if a.save:
        rr.save(str(a.save))
    else:
        url = rr.serve_grpc(grpc_port=a.grpc_port, server_memory_limit=a.memory_limit)
        rr.serve_web_viewer(web_port=a.web_port, open_browser=False, connect_to=url)
        print(f'Rerun: http://localhost:{a.web_port}/?url={quote(url, safe="")}', flush=True)

    palette = PALETTE[a.theme]
    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin='world', name='Global Map', background=palette['background']),
            rrb.TextDocumentView(origin='session', name='Session'),
            column_shares=[7, 3],
        ),
        rrb.BlueprintPanel(state='collapsed'),
        rrb.SelectionPanel(state='collapsed'),
        rrb.TimePanel(state='collapsed'),
    ))
    log_session(rr, a.session, theme=a.theme, point_radius=a.point_radius)
    if a.save:
        rr.disconnect()
        print(f'wrote {a.save}', flush=True)
        return 0
    print('Serving; interrupt to stop.', flush=True)
    try:
        while True:
            time.sleep(2.0)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    sys.exit(main())
