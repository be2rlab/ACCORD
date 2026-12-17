#!/usr/bin/env python3
"""Generate a deterministic, lightweight CPU multi-agent benchmark fixture."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from accord.artifacts import write_manifest
from accord.geometry import tum_line
from accord.mapper import sim3
from accord.mapper.fusion import write_ply


def _scene_depth_world(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-coplanar 3D surface z_world(x, y): slanted wall + raised central box."""
    z = 3.0 + 0.25 * x - 0.15 * y
    in_box = (np.abs(x - 0.4) < 0.65) & (np.abs(y) < 0.55)
    z = np.where(in_box, np.minimum(z, 2.05 + 0.12 * x), z)
    return z


def _raycast_scene(T_world_cam: np.ndarray, K: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Exact depth & textured RGB of the non-coplanar scene from camera pose ``T_world_cam``."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    K_inv = np.linalg.inv(K)
    dirs_cam = np.stack([u, v, np.ones_like(u)], axis=-1) @ K_inv.T  # (H, W, 3)
    R = T_world_cam[:3, :3]
    c = T_world_cam[:3, 3]
    dirs_w = dirs_cam @ R.T

    # Solve ray intersection iteratively against z_w = scene_depth(x_w, y_w).
    t = np.full((h, w), 2.5, dtype=float)
    for _ in range(12):
        pts = c[None, None, :] + t[:, :, None] * dirs_w
        z_surf = _scene_depth_world(pts[..., 0], pts[..., 1])
        denom = np.where(np.abs(dirs_w[..., 2]) > 0.15, dirs_w[..., 2], 0.15)
        t = np.clip(t + (z_surf - pts[..., 2]) / denom, 0.3, 12.0)

    pts_w = c[None, None, :] + t[:, :, None] * dirs_w
    pts_cam = (pts_w - c[None, None, :]) @ R
    depth = np.clip(pts_cam[..., 2], 0.3, 12.0).astype(np.float32)

    # Smooth non-blue texture (keep channel 2 == 0 so Dots matcher only fires on projected landmarks).
    r_ch = np.clip(110 + 45 * np.sin(3.0 * pts_w[..., 0]) * np.cos(3.0 * pts_w[..., 1]), 20, 230).astype(np.uint8)
    g_ch = np.clip(120 + 45 * np.cos(2.5 * pts_w[..., 0] + 1.5 * pts_w[..., 1]), 20, 230).astype(np.uint8)
    rgb = np.stack([r_ch, g_ch, np.zeros((h, w), dtype=np.uint8)], axis=-1)
    return depth, rgb


def _project_dots(pts_world: np.ndarray, T_world_cam: np.ndarray, K: np.ndarray, shape: tuple[int, int], rgb: np.ndarray, id_offset: int = 0) -> None:
    """Stamp numbered 3D landmark dots into ``rgb`` (in-place) with occlusion check."""
    h, w = shape
    T_cam_world = np.linalg.inv(T_world_cam)
    pts_cam = pts_world @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = pts_cam[:, 2]
    front = z > 0.3
    uv = (pts_cam @ K.T)
    u = np.rint(uv[:, 0] / np.maximum(z, 1e-6)).astype(int)
    v = np.rint(uv[:, 1] / np.maximum(z, 1e-6)).astype(int)
    inside = front & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
    for idx in np.flatnonzero(inside):
        dot_id = int(idx + id_offset)
        rgb[v[idx], u[idx]] = [dot_id >> 8, dot_id & 255, 255]


def _make_world_dots(seed: int = 42, count: int = 450) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-1.3, 2.2, size=count)
    ys = rng.uniform(-0.9, 0.9, size=count)
    zs = _scene_depth_world(xs, ys)
    return np.column_stack([xs, ys, zs])


def _write_euroc_gt(data_root: Path, seq: str, stamps_ns: list[int], gt_poses_ref: list[np.ndarray], ref_ply_pts: np.ndarray) -> None:
    mav = data_root / 'euroc' / seq / 'mav0'
    for sub in ('cam0/data', 'imu0', 'state_groundtruth_estimate0', 'pointcloud0'):
        (mav / sub).mkdir(parents=True, exist_ok=True)
    # Minimal placeholder image & imu files so Euroc.__init__ succeeds cleanly.
    (mav / 'cam0/data/1000000000.png').write_bytes(b'')
    (mav / 'cam0/data/1500000000.png').write_bytes(b'')
    (mav / 'imu0/data.csv').write_text('#timestamp,wx,wy,wz,ax,ay,az\n1000000000,0,0,0,0,0,9.81\n', encoding='utf-8')
    rows = ['#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w,q_RS_x,q_RS_y,q_RS_z']
    for ts, T in zip(stamps_ns, gt_poses_ref):
        q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
        qw, qx, qy, qz = q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]
        rows.append(f'{ts},{T[0,3]:.9f},{T[1,3]:.9f},{T[2,3]:.9f},{qw:.9f},{qx:.9f},{qy:.9f},{qz:.9f}')
    (mav / 'state_groundtruth_estimate0/data.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    write_ply(mav / 'pointcloud0/data.ply', ref_ply_pts, np.full((len(ref_ply_pts), 3), 180, dtype=np.uint8))


def _build_agent(
    run_dir: Path,
    agent_id: str,
    run_id: str,
    seq_name: str,
    submap_world_poses: list[list[np.ndarray]],
    submap_stamps_ns: list[list[int]],
    T_G_Ai_true: np.ndarray,
    drift_per_submap: list[np.ndarray],
    depth_bias_logs: list[list[float]],
    K: np.ndarray,
    shape: tuple[int, int],
    world_dots: np.ndarray,
    id_offset: int,
    T_ref_G: np.ndarray,
) -> tuple[list[int], list[np.ndarray]]:
    (run_dir / 'map' / 'submaps').mkdir(parents=True, exist_ok=True)
    T_Ai_G = sim3.inverse(T_G_Ai_true)
    s_g = sim3.scale(T_G_Ai_true)

    submaps_index = {}
    local_nodes = {}
    local_edges = []
    tum_rows = []
    all_gt_stamps = []
    all_gt_poses = []

    prev_sid = None
    prev_T_local = None
    cum_path = 0.0
    for m, (w_poses, stamps, T_drift, d_logs) in enumerate(zip(submap_world_poses, submap_stamps_ns, drift_per_submap, depth_bias_logs)):
        sid = f'{m:06d}'
        center = len(w_poses) // 2
        T_G_center = w_poses[center]
        # True local submap center perturbed by drift in Ai frame.
        T_Ai_center = sim3.validate(T_Ai_G @ T_G_center @ T_drift)
        s_loc = sim3.scale(T_Ai_center)

        depths, confs, rgbs, intrinsics, rel_poses = [], [], [], [], []
        for f_idx, (T_w_cam, ts, d_log) in enumerate(zip(w_poses, stamps, d_logs)):
            depth_true, rgb = _raycast_scene(T_w_cam, K, shape)
            _project_dots(world_dots, T_w_cam, K, shape, rgb, id_offset=id_offset)
            # Store depth in local submap scale with injected bias exp(d_log).
            depth_stored = (depth_true / (s_g * s_loc) * float(np.exp(d_log))).astype(np.float32)
            depths.append(depth_stored)
            confs.append(np.ones(shape, dtype=np.float32))
            rgbs.append(rgb)
            intrinsics.append(K)
            # Relative camera pose in submap frame (scaled by 1/(s_g*s_loc)).
            T_rel_w = np.linalg.inv(T_G_center) @ T_w_cam
            T_rel_loc = np.eye(4, dtype=float)
            T_rel_loc[:3, :3] = T_rel_w[:3, :3]
            T_rel_loc[:3, 3] = T_rel_w[:3, 3] / (s_g * s_loc)
            rel_poses.append(T_rel_loc)

            # Local body/camera trajectory in Ai (matching submap pose + drift).
            T_Ai_frame = sim3.pose(T_Ai_center) @ T_rel_w
            tum_rows.append(tum_line(ts * 1e-9, T_Ai_frame))
            all_gt_stamps.append(ts)
            all_gt_poses.append(T_ref_G @ T_w_cam)

        np.savez_compressed(
            run_dir / 'map' / 'submaps' / f'{sid}.npz',
            depth=np.stack(depths),
            conf=np.stack(confs),
            rgb=np.stack(rgbs),
            intrinsics=np.stack(intrinsics),
            poses=np.stack(rel_poses),
        )
        t_center = stamps[center] * 1e-9
        submaps_index[sid] = {
            'file': f'submaps/{sid}.npz',
            'frame_ids': [str(s) for s in stamps],
            'center': center,
            'timestamp': t_center,
            'scale': 1.0,
            'T_odom_submap': T_Ai_center.tolist(),
            'T_map_submap': T_Ai_center.tolist(),
            'alignment_rmse_m': 0.0,
        }
        if prev_T_local is not None:
            cum_path += float(np.linalg.norm(T_Ai_center[:3, 3] - prev_T_local[:3, 3]))
            rel = sim3.inverse(sim3.pose(prev_T_local)) @ sim3.pose(T_Ai_center)
            span = float(np.linalg.norm(rel[:3, 3]))
            local_edges.append({
                'a': prev_sid,
                'b': sid,
                'kind': 'odometry',
                'measurement': rel.tolist(),
                'sigmas': [max(0.02, 0.01 * span)] * 3 + [np.radians(max(0.5, 0.5 * span))] * 3,
            })
        local_nodes[sid] = {
            't': t_center,
            'path_m': cum_path,
            'T_odom_submap': T_Ai_center.tolist(),
            'T_map_submap': T_Ai_center.tolist(),
        }
        prev_sid = sid
        prev_T_local = T_Ai_center

    (run_dir / 'map' / 'map_index.json').write_text(
        json.dumps({'submaps': submaps_index, 'last_sensor_time': all_gt_stamps[-1] * 1e-9}, indent=2),
        encoding='utf-8',
    )
    (run_dir / 'map' / 'graph.json').write_text(
        json.dumps({'schema': 'accord.local_graph', 'schema_version': 1, 'nodes': local_nodes, 'edges': local_edges}, indent=2),
        encoding='utf-8',
    )
    (run_dir / 'run.json').write_text(json.dumps({
        'state': 'completed',
        'dataset': 'euroc',
        'sequence': seq_name,
        'interval_start': all_gt_stamps[0] * 1e-9,
        'poses': len(all_gt_stamps),
        'config': {'mapping': {
            'voxel_m': 0.04,
            'pixel_step': 4,
            'depth_min_m': 0.15,
            'depth_max_m': 20.0,
            'depth_conf_quantile': 0.2,
        }},
    }, indent=2), encoding='utf-8')
    (run_dir / 'events.jsonl').write_text('{"kind":"done"}\n', encoding='utf-8')
    tum_text = ''.join(tum_rows)
    for name in ('trajectory.tum', 'camera_trajectory.tum', 'map_trajectory.tum', 'map_trajectory_final.tum'):
        (run_dir / name).write_text(tum_text, encoding='utf-8')
    write_manifest(run_dir, agent_id=agent_id, run_id=run_id, session_id='synth', status='completed')
    return all_gt_stamps, all_gt_poses


def generate_fixture(root: Path) -> Path:
    """Generate the full CPU fixture under ``root`` and return path to ``benchmark.yaml``."""
    data_dir = root / 'data'
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    world_dots = _make_world_dots(seed=42, count=500)
    # Dense GT surface cloud covering the scene.
    gx, gy = np.meshgrid(np.linspace(-1.4, 2.3, 90), np.linspace(-1.0, 1.0, 50))
    gz = _scene_depth_world(gx, gy)
    ref_pts_G = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Reference frames: ref_1 = G, ref_2 shifted/rotated from G.
    T_ref1_G = np.eye(4, dtype=float)
    T_ref2_ref1 = np.eye(4, dtype=float)
    T_ref2_ref1[:3, :3] = Rotation.from_euler('zyx', [18.0, -3.0, 2.0], degrees=True).as_matrix()
    T_ref2_ref1[:3, 3] = [0.6, -0.4, 0.15]
    T_ref1_ref2 = np.linalg.inv(T_ref2_ref1)
    T_ref2_G = T_ref2_ref1 @ T_ref1_G

    K_a = np.array([[110.0, 0.0, 64.0], [0.0, 110.0, 48.0], [0.0, 0.0, 1.0]])
    shape_a = (96, 128)
    K_b = np.array([[125.0, 0.0, 72.0], [0.0, 125.0, 56.0], [0.0, 0.0, 1.0]])
    shape_b = (112, 144)

    # Agent A: 5 submaps x 3 frames moving left-to-right + slight vertical motion.
    xs_a = np.linspace(-0.4, 1.2, 5)
    poses_a, stamps_a, drifts_a, bias_a = [], [], [], []
    t_ns = 1_000_000_000
    for m, xc in enumerate(xs_a):
        sub_p, sub_t, sub_b = [], [], []
        for f in range(3):
            T = np.eye(4, dtype=float)
            T[:3, :3] = Rotation.from_euler('zyx', [3.0 * np.sin(0.5 * m), 2.0, 0.0], degrees=True).as_matrix()
            T[:3, 3] = [xc + 0.08 * (f - 1), 0.12 * np.sin(m + 0.3 * f), 0.05 * f]
            sub_p.append(T)
            sub_t.append(t_ns)
            sub_b.append(0.05 * np.sin(m + f))
            t_ns += 500_000_000
        poses_a.append(sub_p)
        stamps_a.append(sub_t)
        drifts_a.append(np.eye(4, dtype=float))
        bias_a.append(sub_b)

    # Agent B: 5 submaps x 3 frames observing overlapping region from slightly offset viewpoint + drift + scale 1.12.
    T_G_Ab_true = sim3.exp(np.array([1.8, -0.9, 0.25, 0.0, 0.0, np.radians(22.0), np.log(1.12)]))
    xs_b = np.linspace(-0.35, 1.25, 5)
    poses_b, stamps_b, drifts_b, bias_b = [], [], [], []
    t_ns_b = 2_000_000_000
    for m, xc in enumerate(xs_b):
        sub_p, sub_t, sub_b = [], [], []
        for f in range(3):
            T = np.eye(4, dtype=float)
            T[:3, :3] = Rotation.from_euler('zyx', [-4.0 * np.cos(0.4 * m), -2.5, 1.5], degrees=True).as_matrix()
            T[:3, 3] = [xc + 0.07 * (f - 1), -0.10 + 0.08 * np.cos(m), 0.12 + 0.04 * f]
            sub_p.append(T)
            sub_t.append(t_ns_b)
            sub_b.append(-0.06 * np.cos(m + 0.5 * f))
            t_ns_b += 500_000_000
        poses_b.append(sub_p)
        stamps_b.append(sub_t)
        # Smooth yaw drift in local frame.
        T_dr = sim3.exp(np.array([0.02 * m, -0.015 * m, 0.0, 0.0, 0.0, np.radians(0.8 * m), 0.0]))
        drifts_b.append(T_dr)
        bias_b.append(sub_b)

    gt_root = data_dir / 'gt'
    st_a, p_a_ref = _build_agent(
        data_dir / 'runs' / 'robot_01', 'robot_01', 'run_01', 'SYNTH_A',
        poses_a, stamps_a, np.eye(4), drifts_a, bias_a, K_a, shape_a, world_dots, 0, T_ref1_G,
    )
    st_b, p_b_ref = _build_agent(
        data_dir / 'runs' / 'robot_02', 'robot_02', 'run_02', 'SYNTH_B',
        poses_b, stamps_b, T_G_Ab_true, drifts_b, bias_b, K_b, shape_b, world_dots, 0, T_ref2_G,
    )
    # Disjoint negative agent with offset dot IDs.
    st_c, p_c_ref = _build_agent(
        data_dir / 'runs' / 'robot_03', 'robot_03', 'run_03', 'SYNTH_C',
        poses_b, stamps_b, np.eye(4), drifts_a, bias_b, K_b, shape_b, world_dots, 4000, T_ref1_G,
    )

    _write_euroc_gt(gt_root, 'SYNTH_A', st_a, p_a_ref, ref_pts_G @ T_ref1_G[:3, :3].T + T_ref1_G[:3, 3])
    _write_euroc_gt(gt_root, 'SYNTH_B', st_b, p_b_ref, ref_pts_G @ T_ref2_G[:3, :3].T + T_ref2_G[:3, 3])
    _write_euroc_gt(gt_root, 'SYNTH_C', st_c, p_c_ref, ref_pts_G)

    # Sessions.
    sess_pos = {
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': 'synth_pos',
        'reference_agent_id': 'robot_01',
        'agents': [
            {'agent_id': 'robot_01', 'run_id': 'run_01', 'artifact': 'runs/robot_01', 'coordinate_frame': 'odom_1', 'time_unit': 'ns', 'length_unit': 'm', 'handedness': 'right'},
            {'agent_id': 'robot_02', 'run_id': 'run_02', 'artifact': 'runs/robot_02', 'coordinate_frame': 'odom_2', 'time_unit': 'ns', 'length_unit': 'm', 'handedness': 'right'},
        ],
    }
    sess_neg = {
        'schema': 'accord.multi_agent',
        'schema_version': 1,
        'session_id': 'synth_neg',
        'reference_agent_id': 'robot_01',
        'agents': [
            {'agent_id': 'robot_01', 'run_id': 'run_01', 'artifact': 'runs/robot_01', 'coordinate_frame': 'odom_1', 'time_unit': 'ns', 'length_unit': 'm', 'handedness': 'right'},
            {'agent_id': 'robot_03', 'run_id': 'run_03', 'artifact': 'runs/robot_03', 'coordinate_frame': 'odom_3', 'time_unit': 'ns', 'length_unit': 'm', 'handedness': 'right'},
        ],
    }
    (data_dir / 'session_pos.yaml').write_text(yaml.safe_dump(sess_pos, sort_keys=False), encoding='utf-8')
    (data_dir / 'session_neg.yaml').write_text(yaml.safe_dump(sess_neg, sort_keys=False), encoding='utf-8')

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    ref_manifest = {
        'common_frame': 'ref_1',
        'reference_voxel_m': 0.04,
        'references': [
            {
                'reference_id': 'ref_a',
                'frame': 'ref_1',
                'ply_path': 'gt/euroc/SYNTH_A/mav0/pointcloud0/data.ply',
                'sha256': sha(gt_root / 'euroc/SYNTH_A/mav0/pointcloud0/data.ply'),
                'agents': ['robot_01'],
                'T_common_ref': np.eye(4, dtype=float).tolist(),
                'transform_source': 'fixture_truth',
                'alignment_error_m': 0.0,
            },
            {
                'reference_id': 'ref_b',
                'frame': 'ref_2',
                'ply_path': 'gt/euroc/SYNTH_B/mav0/pointcloud0/data.ply',
                'sha256': sha(gt_root / 'euroc/SYNTH_B/mav0/pointcloud0/data.ply'),
                'agents': ['robot_02'],
                'T_common_ref': T_ref1_ref2.tolist(),
                'transform_source': 'fixture_truth',
                'alignment_error_m': 0.0,
            },
        ],
    }
    (data_dir / 'reference_manifest.yaml').write_text(yaml.safe_dump(ref_manifest, sort_keys=False), encoding='utf-8')

    bench_cfg = {
        'defaults': {
            'matcher': 'dots',
            'seeds': [0],
            'voxel_m': 0.04,
            'pixel_step': 2,
            'cfg': {
                'vpr_min_similarity': 0.2,
                'vpr_top_k': 3,
                'revisit_min_shared': 40,
                'joint_min_shared': 40,
            },
        },
        'variants': [
            {'id': 'S', 'kind': 'solo'},
            {'id': 'R', 'mode': 'auto', 'dof': 7, 'revisit': False, 'cfg': {'agent_transform_mode': 'rigid_se3', 'pcm_mode': 'off', 'enable_pose_guided_stage2': False, 'gravity_prior_deg': 2.0}},
            {'id': 'A0', 'mode': 'auto', 'dof': 7, 'revisit': False, 'cfg': {'agent_transform_mode': 'submap_sim3', 'pcm_mode': 'off', 'enable_pose_guided_stage2': False, 'gravity_prior_deg': 2.0}},
            {'id': 'A1', 'inherits': 'A0', 'cfg': {'pcm_mode': 'fixed'}},
            {'id': 'A2', 'inherits': 'A1', 'cfg': {'pcm_mode': 'drift'}},
            {'id': 'A3', 'inherits': 'A2', 'cfg': {'enable_pose_guided_stage2': True, 'enable_post_solve_pruning': True}},
            {'id': 'G5', 'inherits': 'A3', 'dof': 5, 'cfg': {'gravity_prior_deg': 0.0}},
            {'id': 'G7', 'inherits': 'A3', 'dof': 7, 'cfg': {'gravity_prior_deg': 0.0}},
            {'id': 'D1', 'inherits': 'A3', 'revisit': True, 'cfg': {'revisit_scope': 'intra_agent', 'fuse_weighted': True}},
            {'id': 'D2', 'inherits': 'A3', 'revisit': True, 'cfg': {'revisit_scope': 'all', 'fuse_weighted': True}},
            {'id': 'D3', 'inherits': 'D2', 'cfg': {'fuse_weighted': False}},
            {'id': 'U', 'inherits': 'A3', 'cfg': {'pcm_mode': 'uncertainty'}},
            {'id': 'J0', 'inherits': 'A3', 'revisit': False, 'cfg': {'joint_refinement': True, 'joint_lock_poses': True}},
            {'id': 'J', 'inherits': 'A3', 'revisit': False, 'cfg': {'joint_refinement': True, 'joint_lock_poses': False}},
            {'id': 'UJ', 'inherits': 'U', 'revisit': False, 'cfg': {'joint_refinement': True, 'joint_lock_poses': False}},
        ],
        'cases': [
            {
                'case_id': 'synth_pos',
                'session': 'data/session_pos.yaml',
                'data_root': 'data/gt',
                'reference_manifest': 'data/reference_manifest.yaml',
                'capture_type': 'synthetic',
                'device_ids': ['synth_cam_a', 'synth_cam_b'],
                'recording_ids': ['synth_rec_a', 'synth_rec_b'],
                'duration_s': 7.5,
                'overlap_s': 7.5,
                'split': 'dev',
                'expected_agents': ['robot_01', 'robot_02'],
                'negative': False,
            },
            {
                'case_id': 'synth_neg',
                'session': 'data/session_neg.yaml',
                'data_root': 'data/gt',
                'reference_manifest': None,
                'capture_type': 'synthetic',
                'device_ids': ['synth_cam_a', 'synth_cam_c'],
                'recording_ids': ['synth_rec_a', 'synth_rec_c'],
                'duration_s': 7.5,
                'overlap_s': 0.0,
                'split': 'dev',
                'expected_agents': ['robot_01', 'robot_03'],
                'negative': True,
            },
        ],
    }
    bench_path = root / 'benchmark.yaml'
    bench_path.write_text(yaml.safe_dump(bench_cfg, sort_keys=False), encoding='utf-8')
    return bench_path


if __name__ == '__main__':
    out = generate_fixture(Path(__file__).resolve().parent)
    print(f'Generated CPU fixture -> {out}')
