#!/usr/bin/env python3
"""Render a high-resolution Rerun-style 3D preview image from a fused multi-agent session."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

from view_session import AGENT_COLORS, PALETTE, load_session_scene  # noqa: E402


def _rgb_to_bgr(color):
    return (int(color[2]), int(color[1]), int(color[0]))


def _look_at_camera(target, azim_deg, elev_deg, dist, width, height, fov_factor=0.95):
    az = np.radians(float(azim_deg))
    el = np.radians(float(elev_deg))
    offset = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    eye = np.asarray(target, dtype=np.float64) + offset
    fwd = -offset / max(float(np.linalg.norm(offset)), 1e-9)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-9)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)
    R_cw = np.vstack([right, down, fwd])
    f = float(fov_factor) * float(max(width, height))
    K = np.array([[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return eye, R_cw, K


def _project_points(pts, eye, R_cw, K):
    cam = (np.asarray(pts, dtype=np.float64) - eye[None, :]) @ R_cw.T
    z = cam[:, 2]
    ok = z > 0.15
    u = np.empty(len(pts), dtype=np.float64)
    v = np.empty(len(pts), dtype=np.float64)
    u[:] = np.nan
    v[:] = np.nan
    u[ok] = K[0, 0] * (cam[ok, 0] / z[ok]) + K[0, 2]
    v[ok] = K[1, 1] * (cam[ok, 1] / z[ok]) + K[1, 2]
    return u, v, z, cam


def _clip_and_draw_segment(img, p0_cam, p1_cam, K, color_bgr, thickness=1, z_near=0.2):
    z0, z1 = float(p0_cam[2]), float(p1_cam[2])
    if z0 < z_near and z1 < z_near:
        return
    if z0 < z_near:
        t = (z_near - z0) / max(z1 - z0, 1e-9)
        p0_cam = p0_cam + t * (p1_cam - p0_cam)
    elif z1 < z_near:
        t = (z_near - z1) / max(z0 - z1, 1e-9)
        p1_cam = p1_cam + t * (p0_cam - p1_cam)
    u0 = int(round(K[0, 0] * p0_cam[0] / p0_cam[2] + K[0, 2]))
    v0 = int(round(K[1, 1] * p0_cam[1] / p0_cam[2] + K[1, 2]))
    u1 = int(round(K[0, 0] * p1_cam[0] / p1_cam[2] + K[0, 2]))
    v1 = int(round(K[1, 1] * p1_cam[1] / p1_cam[2] + K[1, 2]))
    h, w = img.shape[:2]
    if max(abs(u0), abs(v0), abs(u1), abs(v1)) > 10 * max(w, h):
        return
    cv2.line(img, (u0, v0), (u1, v1), color_bgr, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_ground_grid(canvas, target, extent, z_floor, eye, R_cw, K):
    step_minor = 1.0 if extent <= 60.0 else 2.0
    step_major = 5.0 if extent <= 60.0 else 10.0
    half = np.ceil(max(extent * 0.85, 8.0) / step_major) * step_major
    cx = round(float(target[0]) / step_major) * step_major
    cy = round(float(target[1]) / step_major) * step_major

    xs = np.arange(cx - half, cx + half + 0.5 * step_minor, step_minor)
    ys = np.arange(cy - half, cy + half + 0.5 * step_minor, step_minor)
    minor_bgr = (39, 30, 25)
    major_bgr = (60, 46, 38)

    lines = []
    for x in xs:
        is_major = abs((x - cx) % step_major) < 1e-4 or abs(step_major - ((x - cx) % step_major)) < 1e-4
        lines.append((np.array([[x, cy - half, z_floor], [x, cy + half, z_floor]]), major_bgr if is_major else minor_bgr))
    for y in ys:
        is_major = abs((y - cy) % step_major) < 1e-4 or abs(step_major - ((y - cy) % step_major)) < 1e-4
        lines.append((np.array([[cx - half, y, z_floor], [cx + half, y, z_floor]]), major_bgr if is_major else minor_bgr))

    # Draw minor first, then major cleanly.
    for is_maj in (False, True):
        tgt_col = major_bgr if is_maj else minor_bgr
        for seg, col in lines:
            if col != tgt_col:
                continue
            cam = (seg - eye[None, :]) @ R_cw.T
            _clip_and_draw_segment(canvas, cam[0], cam[1], K, col, thickness=1)


def _auto_frame_camera(core_pts, target, azim_deg, elev_deg, zoom, width, height):
    dist = max(float(np.linalg.norm(core_pts.max(axis=0) - core_pts.min(axis=0))), 2.0) * 1.15
    for _ in range(4):
        eye, R_cw, K = _look_at_camera(target, azim_deg, elev_deg, dist, width, height)
        u, v, z, _ = _project_points(core_pts, eye, R_cw, K)
        valid = np.isfinite(u) & (z > 0.2)
        if valid.sum() < 2:
            dist *= 1.5
            continue
        span_u = max(float(np.nanmax(u[valid]) - np.nanmin(u[valid])), 10.0)
        span_v = max(float(np.nanmax(v[valid]) - np.nanmin(v[valid])), 10.0)
        fill = max(span_u / (0.78 * width), span_v / (0.76 * height))
        dist *= fill
    dist /= max(float(zoom), 0.1)
    eye, R_cw, K = _look_at_camera(target, azim_deg, elev_deg, dist, width, height)
    # Recenter 2D bounding box slightly right/down to leave top-left HUD clear.
    u, v, z, _ = _project_points(core_pts, eye, R_cw, K)
    valid = np.isfinite(u) & (z > 0.2)
    if valid.any():
        mid_u = 0.5 * (float(np.nanmin(u[valid])) + float(np.nanmax(u[valid])))
        mid_v = 0.5 * (float(np.nanmin(v[valid])) + float(np.nanmax(v[valid])))
        du = (mid_u - 0.55 * width) * float(np.median(z[valid])) / K[0, 0]
        dv = (mid_v - 0.57 * height) * float(np.median(z[valid])) / K[1, 1]
        target = target + du * R_cw[0] + dv * R_cw[1]
        eye, R_cw, K = _look_at_camera(target, azim_deg, elev_deg, dist, width, height)
    return target, eye, R_cw, K


def _render_point_cloud(canvas, xyz, rgb, eye, R_cw, K, point_size=2):
    if not len(xyz):
        return
    h, w = canvas.shape[:2]
    u, v, z, _ = _project_points(xyz, eye, R_cw, K)
    keep = np.isfinite(u) & (z > 0.2)
    if not np.any(keep):
        return
    ui = np.rint(u[keep]).astype(np.int32)
    vi = np.rint(v[keep]).astype(np.int32)
    zk = z[keep]
    in_bounds = (ui >= 1) & (ui < w - 1) & (vi >= 1) & (vi < h - 1)
    if not np.any(in_bounds):
        return
    ui, vi, zk = ui[in_bounds], vi[in_bounds], zk[in_bounds]
    rgb_k = rgb[keep][in_bounds]

    order = np.argsort(-zk, kind='mergesort')
    ui, vi, zk = ui[order], vi[order], zk[order]
    bgr = rgb_k[order][:, ::-1].astype(np.float32)

    # Subtle depth cue (near slightly crisper, far slightly darker) like OpenGL/Rerun fog-free shading.
    z_lo, z_hi = float(np.percentile(zk, 5)), max(float(np.percentile(zk, 95)), 1.0)
    shade = np.clip(1.04 - 0.16 * (zk - z_lo) / max(z_hi - z_lo, 1e-3), 0.80, 1.04)[:, None]
    bgr = np.clip(bgr * shade, 0, 255).astype(np.uint8)

    ps = int(point_size)
    if ps <= 1:
        offsets = ((0, 0),)
    elif ps == 2:
        offsets = ((0, 0), (1, 0), (0, 1), (1, 1))
    else:
        offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

    for dy, dx in offsets:
        canvas[vi + dy, ui + dx] = bgr


def _draw_hud(canvas, session_dir, scene, title):
    report = scene['report'] or {}
    eval_path = Path(session_dir) / 'evaluation.json'
    ev = json.loads(eval_path.read_text(encoding='utf-8')) if eval_path.is_file() else {}

    agents = sorted(scene['trajectories'])
    if not agents:
        agents = sorted(report.get('agents') or {})

    header = title or str(report.get('session_id', Path(session_dir).name))
    cs = report.get('constraints_summary') or {}
    n_reg = report.get('registered_agent_count', len(agents))
    n_tot = report.get('agent_count', len(agents))
    pts = int(report.get('fused_points', len(scene['xyz'])))
    metrics_line = f"{n_reg}/{n_tot} agents | {cs.get('accepted', 0)} constraints | {pts / 1e6:.2f}M pts"

    gt_line = None
    joint = (ev.get('joint_multi_agent_ate') or {}).get('overall')
    surf = ev.get('surface') or {}
    if joint:
        gt_line = f"Joint ATE: {joint['rmse_m']:.3f} m (max {joint['max_m']:.2f} m)"
        f1_20 = ((surf.get('thresholds') or {}).get('0.20') or {}).get('f1')
        f1_10 = ((surf.get('thresholds') or {}).get('0.10') or {}).get('f1')
        if f1_20 is not None:
            gt_line += f" | F1@20cm: {f1_20:.3f}"
        elif f1_10 is not None:
            gt_line += f" | F1@10cm: {f1_10:.3f}"

    agent_info = report.get('agents') or {}
    lines_agents = []
    for idx, aid in enumerate(agents):
        col = _rgb_to_bgr(AGENT_COLORS[idx % len(AGENT_COLORS)])
        sc = (agent_info.get(aid) or {}).get('scale')
        label = f"{aid} (s={sc:.3f})" if sc is not None else aid
        lines_agents.append((col, label))

    font = cv2.FONT_HERSHEY_SIMPLEX
    pad_x, pad_y = 20, 18
    row_h = 26
    text_widths = [
        cv2.getTextSize(header, font, 0.72, 2)[0][0],
        cv2.getTextSize(metrics_line, font, 0.52, 1)[0][0],
    ]
    if gt_line:
        text_widths.append(cv2.getTextSize(gt_line, font, 0.52, 1)[0][0])
    for _, lbl in lines_agents:
        text_widths.append(24 + cv2.getTextSize(lbl, font, 0.54, 1)[0][0])

    box_w = min(max(text_widths) + 2 * pad_x, canvas.shape[1] - 40)
    box_h = 2 * pad_y + 32 + 24 + (24 if gt_line else 0) + len(lines_agents) * row_h + 18

    x0, y0 = 20, 20
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (24, 20, 17), thickness=-1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (70, 58, 48), thickness=1)

    y = y0 + pad_y + 22
    cv2.putText(canvas, header, (x0 + pad_x, y), font, 0.72, (245, 240, 235), 2, cv2.LINE_AA)
    y += 28
    cv2.putText(canvas, metrics_line, (x0 + pad_x, y), font, 0.52, (205, 198, 190), 1, cv2.LINE_AA)
    if gt_line:
        y += 24
        cv2.putText(canvas, gt_line, (x0 + pad_x, y), font, 0.52, (165, 225, 170), 1, cv2.LINE_AA)
    y += 26
    for col, lbl in lines_agents:
        cv2.circle(canvas, (x0 + pad_x + 7, y - 5), 6, col, -1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, lbl, (x0 + pad_x + 22, y), font, 0.54, (238, 233, 228), 1, cv2.LINE_AA)
        y += row_h
    cv2.circle(canvas, (x0 + pad_x + 7, y - 5), 4, _rgb_to_bgr(PALETTE['dark']['inter_edge']), -1, lineType=cv2.LINE_AA)
    cv2.putText(canvas, 'inter-agent constraints', (x0 + pad_x + 22, y), font, 0.50, (220, 170, 215), 1, cv2.LINE_AA)


def render_preview(
    session_dir,
    out_path,
    width=1600,
    height=1000,
    azim=38.0,
    elev=34.0,
    zoom=1.05,
    title=None,
    max_edges=120,
    point_size=2,
):
    scene = load_session_scene(session_dir)
    xyz = scene['xyz']
    rgb = scene['rgb']
    trajs = [pts for _, pts in sorted(scene['trajectories'].items()) if len(pts)]
    if not trajs and not len(xyz):
        raise ValueError(f'No trajectories or point cloud found under {session_dir}')

    # Frame around trajectories + dense central point cloud (ignoring distant 2% outliers).
    ref_blocks = list(trajs)
    if len(xyz):
        lo, hi = np.percentile(xyz, [2.0, 98.0], axis=0)
        core_mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
        if core_mask.any():
            ref_blocks.append(xyz[core_mask][::max(1, int(core_mask.sum()) // 20000)])
    core_pts = np.vstack(ref_blocks)
    target = 0.5 * (core_pts.min(axis=0) + core_pts.max(axis=0))
    extent = float(np.linalg.norm(core_pts.max(axis=0) - core_pts.min(axis=0)))

    target, eye, R_cw, K = _auto_frame_camera(core_pts, target, azim, elev, zoom, width, height)

    bg_bgr = _rgb_to_bgr(PALETTE['dark']['background'])
    canvas = np.full((height, width, 3), bg_bgr, dtype=np.uint8)

    traj_all = np.vstack(trajs) if trajs else core_pts
    z_floor = float(np.percentile(traj_all[:, 2], 5) - 1.3)
    if len(xyz):
        z_floor = max(z_floor, float(np.percentile(xyz[:, 2], 1.5)) - 0.1)
    _draw_ground_grid(canvas, target, extent, z_floor, eye, R_cw, K)

    _render_point_cloud(canvas, xyz, rgb, eye, R_cw, K, point_size=point_size)

    # Inter-agent constraints (semi-transparent magenta).
    edges = scene['inter_edges']
    if len(edges):
        if len(edges) > max_edges:
            pick = np.linspace(0, len(edges) - 1, int(max_edges)).astype(int)
            edges = edges[pick]
        edge_layer = canvas.copy()
        edge_bgr = _rgb_to_bgr(PALETTE['dark']['inter_edge'])
        for seg in edges:
            cam = (seg - eye[None, :]) @ R_cw.T
            _clip_and_draw_segment(edge_layer, cam[0], cam[1], K, edge_bgr, thickness=2)
        cv2.addWeighted(edge_layer, 0.58, canvas, 0.42, 0.0, canvas)

    # Trajectories with subtle dark halo + vivid agent colors.
    for idx, (_, pts) in enumerate(sorted(scene['trajectories'].items())):
        if len(pts) < 2:
            continue
        col = _rgb_to_bgr(AGENT_COLORS[idx % len(AGENT_COLORS)])
        cam = (pts - eye[None, :]) @ R_cw.T
        for i in range(len(cam) - 1):
            _clip_and_draw_segment(canvas, cam[i], cam[i + 1], K, bg_bgr, thickness=5)
        for i in range(len(cam) - 1):
            _clip_and_draw_segment(canvas, cam[i], cam[i + 1], K, col, thickness=3)

    # White submap graph nodes.
    if scene['submap_positions']:
        pos = np.stack([scene['submap_positions'][k] for k in sorted(scene['submap_positions'])])
        u, v, z, _ = _project_points(pos, eye, R_cw, K)
        ok = np.isfinite(u) & (z > 0.2)
        node_bgr = _rgb_to_bgr(PALETTE['dark']['node'])
        for px, py in zip(np.rint(u[ok]).astype(int), np.rint(v[ok]).astype(int)):
            if 0 <= px < width and 0 <= py < height:
                cv2.circle(canvas, (px, py), 4, bg_bgr, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 2, node_bgr, -1, lineType=cv2.LINE_AA)

    _draw_hud(canvas, session_dir, scene, title)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        raise RuntimeError(f'Failed to write image to {out_path}')
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True, help='fused multi-agent session output directory')
    p.add_argument('--out', type=Path, required=True, help='output preview image path (.jpg or .png)')
    p.add_argument('--width', type=int, default=1600)
    p.add_argument('--height', type=int, default=1000)
    p.add_argument('--azim', type=float, default=38.0, help='camera azimuth in degrees')
    p.add_argument('--elev', type=float, default=34.0, help='camera elevation in degrees')
    p.add_argument('--zoom', type=float, default=1.05, help='camera zoom multiplier')
    p.add_argument('--title', type=str, default=None, help='optional header title in HUD')
    p.add_argument('--max-edges', type=int, default=120)
    p.add_argument('--point-size', type=int, default=2)
    a = p.parse_args(argv)
    out = render_preview(
        a.session,
        a.out,
        width=a.width,
        height=a.height,
        azim=a.azim,
        elev=a.elev,
        zoom=a.zoom,
        title=a.title,
        max_edges=a.max_edges,
        point_size=a.point_size,
    )
    print(f'Rendered preview -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
