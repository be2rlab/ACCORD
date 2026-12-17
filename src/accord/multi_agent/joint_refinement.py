"""Joint Sim(3) submap pose and per-image log-depth refinement (P3)."""
from __future__ import annotations

import os
import warnings

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from ..mapper import revisit, sim3
from ..mapper.filtering import usable


def _resolve_joint_torch_device(device=None):
    """Return ``(torch, torch.device)`` when PyTorch GPU (or explicit ``torch_cpu``) is active, else ``(None, None)``."""
    req = os.environ.get('ACCORD_JOINT_DEVICE', '').strip().lower() if device is None else str(device).strip().lower()
    if req == 'cpu':
        return None, None
    try:
        import torch
    except ImportError:
        return None, None
    if req == 'torch_cpu':
        return torch, torch.device('cpu')
    if req in ('', 'auto', 'cuda') and torch.cuda.is_available():
        return torch, torch.device('cuda')
    return None, None

DEFAULT_JOINT_CFG = {
    'depth_min_m': 0.15,
    'depth_max_m': 20.0,
    'depth_conf_quantile': 0.2,
    'revisit_step': 6,
    'revisit_max_angle_deg': 30.0,
    'revisit_gate_log': 0.5,
    'revisit_min_shared': 500,
    'joint_shrink': 2,
    'joint_lambda_d': 1.0,
    'joint_sigma_d': 0.05,
    'joint_huber_delta': 2.0,
    'joint_lambda_c': 1.0,
    'joint_sigma_c': 0.15,
    'joint_outer_iters': 3,
    'joint_inner_iters': 8,
    'joint_samples_per_pair': 64,
    'joint_max_pairs_per_frame': 12,
    'joint_max_cand_per_frame': 24,
    'joint_max_total_pairs': 4000,
    'joint_max_abs_c': 0.5,
    'joint_min_scale': 0.1,
    'joint_max_scale': 10.0,
}


def _validate_joint_cfg(cfg: dict) -> dict:
    jc = dict(DEFAULT_JOINT_CFG, **(cfg or {}))
    for key in ('joint_lambda_d', 'joint_lambda_c'):
        if float(jc[key]) < 0.0 or not np.isfinite(float(jc[key])):
            raise ValueError(f'{key} must be finite and non-negative')
    for key in ('joint_sigma_d', 'joint_sigma_c', 'joint_huber_delta', 'joint_max_abs_c'):
        if float(jc[key]) <= 0.0 or not np.isfinite(float(jc[key])):
            raise ValueError(f'{key} must be finite and positive')
    for key in (
        'joint_outer_iters', 'joint_inner_iters', 'joint_samples_per_pair',
        'joint_max_pairs_per_frame', 'joint_max_cand_per_frame', 'joint_max_total_pairs', 'joint_shrink',
    ):
        if int(jc[key]) < 1:
            raise ValueError(f'{key} must be >= 1')
    return jc


def _prepare_frames(submaps: list[dict], local_poses: dict[str, np.ndarray], jc: dict):
    """Extract normalized submap frames, downsampled usable depth maps, and bounds."""
    shrink = max(1, int(jc['joint_shrink']))
    if any(min(sm['depth'].shape[1:]) < 80 for sm in submaps):
        shrink = 1
    grid = np.diag([1.0 / shrink, 1.0 / shrink, 1.0])

    frames = []
    sm_id_to_idx = {}
    sm_frame_ranges = {}
    frame_id_counts: dict[str, int] = {}

    for m_idx, sm in enumerate(submaps):
        sm_id = sm['id']
        sm_id_to_idx[sm_id] = m_idx
        s_loc = sim3.scale(local_poses[sm_id])
        first_f = len(frames)
        n_frames = len(sm['depth'])
        for f_idx in range(n_frames):
            raw_d = sm['depth'][f_idx]
            raw_conf = sm['conf'][f_idx]
            raw_sky = sm['sky'][f_idx] if 'sky' in sm else None
            ok = usable(raw_d, jc, raw_sky, raw_conf)
            if 'valid' in sm:
                ok &= np.asarray(sm['valid'][f_idx], bool)
            depth = np.where(ok, raw_d, np.nan)[::shrink, ::shrink].astype(np.float32)
            conf = np.asarray(raw_conf, np.float32)[::shrink, ::shrink]
            K = grid @ np.asarray(sm['intrinsics'][f_idx], float)
            b = revisit._image_bounds_and_fov(depth, K, gate=float(jc['revisit_gate_log']))
            T_loc_f = np.asarray(sm['poses'][f_idx], float)
            R_f = T_loc_f[:3, :3].copy()
            t_bar_f = T_loc_f[:3, 3] / s_loc
            fid = sm['frame_ids'][f_idx] if 'frame_ids' in sm else f'{sm_id}:{f_idx}'
            frame_id_counts[fid] = frame_id_counts.get(fid, 0) + 1
            frames.append({
                'global_idx': len(frames),
                'sm_idx': m_idx,
                'sm_id': sm_id,
                'agent_id': sm.get('agent_id', ''),
                'local_idx': f_idx,
                'frame_id': fid,
                'depth': depth,
                'conf': conf,
                'K': K,
                'K_inv_T': np.linalg.inv(K).T,
                'R_f': R_f,
                't_bar_f': t_bar_f,
                'bounds': b,
            })
        sm_frame_ranges[sm_id] = (first_f, len(frames))

    shared_frame_count = sum(1 for c in frame_id_counts.values() if c > 1)
    return frames, sm_id_to_idx, sm_frame_ranges, shrink, shared_frame_count


def _precompute_frame_rays(frames: list[dict], jc: dict, shrink: int) -> list[np.ndarray | None]:
    """Precompute sampled valid camera rays for each frame once per solve."""
    shrink = max(1, int(shrink))
    step = max(1, int(jc['revisit_step']) // shrink)
    need = int(jc.get('joint_min_shared', jc['revisit_min_shared']))
    min_pts = min(100, max(10, need))
    out: list[np.ndarray | None] = []
    for fi in frames:
        d_src = fi['depth']
        h_i, w_i = d_src.shape
        v_g, u_g = np.mgrid[step // 2:h_i:step, step // 2:w_i:step]
        v_g, u_g = v_g.ravel(), u_g.ravel()
        z_raw = d_src[v_g, u_g]
        keep = np.isfinite(z_raw) & (z_raw > 0)
        if int(keep.sum()) < min_pts:
            out.append(None)
            continue
        u_g, v_g, z_raw = u_g[keep], v_g[keep], z_raw[keep].astype(float)
        ray_cam = (np.column_stack((u_g, v_g, np.ones(len(z_raw)))) @ fi['K_inv_T']) * z_raw[:, None]
        out.append(ray_cam)
    return out


def _project_one_to_targets_numpy(
    i: int,
    target_indices: list[int],
    frames: list[dict],
    precomputed_rays: list[np.ndarray | None],
    T_w_cam: np.ndarray,
    T_w_cam_R32: np.ndarray,
    T_w_cam_t32: np.ndarray,
    K_all_T32: np.ndarray,
    scales: np.ndarray,
    depth_min: float,
    cos_min: float,
    gate: float,
    need: int,
    max_samples: int,
    dir_counts: np.ndarray,
    dir_samples: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    chunk_size: int = 64,
) -> list[int]:
    """Project source frame ``i`` into candidate targets grouped by shape (NumPy CPU); return passed targets."""
    ray_cam = precomputed_rays[i]
    if ray_cam is None or not target_indices:
        return []

    X_w = (ray_cam * scales[i]) @ T_w_cam[i, :3, :3].T + T_w_cam[i, :3, 3]
    X_w32 = X_w.astype(np.float32)
    own32 = (X_w - T_w_cam[i, :3, 3]).astype(np.float32)
    own_norm32 = np.maximum(np.linalg.norm(own32, axis=1), 1e-9).astype(np.float32)

    by_shape: dict[tuple[int, int], list[int]] = {}
    for j in target_indices:
        by_shape.setdefault(frames[int(j)]['depth'].shape, []).append(int(j))

    passed: list[int] = []
    for (h_j, w_j), shape_js in by_shape.items():
        for k0 in range(0, len(shape_js), chunk_size):
            js = np.asarray(shape_js[k0:k0 + chunk_size], dtype=np.int32)
            rel = X_w32[None, :, :] - T_w_cam_t32[js][:, None, :]
            Xc = np.matmul(rel, T_w_cam_R32[js])
            zc = Xc[..., 2]
            uvw = np.matmul(Xc, K_all_T32[js])
            with np.errstate(divide='ignore', invalid='ignore'):
                ub = np.rint(uvw[..., 0] / zc).astype(np.int32)
                vb = np.rint(uvw[..., 1] / zc).astype(np.int32)
                rel_norm = np.maximum(np.linalg.norm(rel, axis=2), 1e-9)
                cos_ang = np.einsum('bnk,nk->bn', rel, own32) / (rel_norm * own_norm32[None, :])
            ok_batch = (zc > depth_min) & (ub >= 0) & (ub < w_j) & (vb >= 0) & (vb < h_j) & (cos_ang >= cos_min)
            cand_rows = np.flatnonzero(ok_batch.sum(axis=1) >= need)
            if not len(cand_rows):
                continue
            for b_idx in cand_rows:
                j = int(js[b_idx])
                fj = frames[j]
                idx_ok = np.flatnonzero(ok_batch[b_idx])
                zb_raw = fj['depth'][vb[b_idx, idx_ok], ub[b_idx, idx_ok]].astype(float)
                valid_zb = np.isfinite(zb_raw) & (zb_raw > 0)
                idx_ok = idx_ok[valid_zb]
                if len(idx_ok) < need:
                    continue
                zb_corr_w = zb_raw[valid_zb] * scales[j]
                r_log = np.log(zc[b_idx, idx_ok].astype(float)) - np.log(zb_corr_w)
                in_gate = np.isfinite(r_log) & (np.abs(r_log) < gate)
                idx_ok = idx_ok[in_gate]
                if len(idx_ok) < need:
                    continue
                dir_counts[i, j] = len(idx_ok)
                zb_raw_kept = zb_raw[valid_zb][in_gate]
                sel = np.linspace(0, len(idx_ok) - 1, min(len(idx_ok), max_samples), dtype=int)
                dir_samples[(i, j)] = (ray_cam[idx_ok[sel]], zb_raw_kept[sel])
                passed.append(j)
    return passed


def _project_one_to_targets_torch(
    i: int,
    target_indices: list[int],
    frames: list[dict],
    precomputed_rays: list[np.ndarray | None],
    T_w_cam: np.ndarray,
    scales: np.ndarray,
    depth_min: float,
    cos_min: float,
    gate: float,
    need: int,
    max_samples: int,
    dir_counts: np.ndarray,
    dir_samples: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    torch_mod,
    dev,
    T_R32_t,
    T_t32_t,
    K_T32_t,
    scales_t,
    depth_gpu_cache: dict[int, object],
    chunk_size: int = 64,
) -> list[int]:
    """Project source frame ``i`` into candidate targets grouped by shape on PyTorch GPU/CPU."""
    ray_cam = precomputed_rays[i]
    if ray_cam is None or not target_indices:
        return []

    def _get_depth(k: int):
        cached = depth_gpu_cache.get(k)
        if cached is None or cached.device != dev:
            cached = torch_mod.as_tensor(frames[k]['depth'], dtype=torch_mod.float32, device=dev)
            depth_gpu_cache[k] = cached
        return cached

    with torch_mod.no_grad():
        X_w = (ray_cam * scales[i]) @ T_w_cam[i, :3, :3].T + T_w_cam[i, :3, 3]
        X_w_t = torch_mod.as_tensor(X_w, dtype=torch_mod.float32, device=dev)
        own_t = torch_mod.as_tensor(X_w - T_w_cam[i, :3, 3], dtype=torch_mod.float32, device=dev)
        own_norm_t = torch_mod.clamp(torch_mod.linalg.norm(own_t, dim=1), min=1e-9)

        by_shape: dict[tuple[int, int], list[int]] = {}
        for j in target_indices:
            by_shape.setdefault(frames[int(j)]['depth'].shape, []).append(int(j))

        passed: list[int] = []
        zero_idx = torch_mod.zeros(1, dtype=torch_mod.int64, device=dev)
        for (h_j, w_j), shape_js in by_shape.items():
            if h_j == 0 or w_j == 0:
                continue
            for k0 in range(0, len(shape_js), chunk_size):
                js = shape_js[k0:k0 + chunk_size]
                js_t = torch_mod.as_tensor(js, dtype=torch_mod.int64, device=dev)
                depths_b = torch_mod.stack([_get_depth(k) for k in js])
                rel = X_w_t.unsqueeze(0) - T_t32_t[js_t].unsqueeze(1)
                Xc = torch_mod.bmm(rel, T_R32_t[js_t])
                zc = Xc[..., 2]
                uvw = torch_mod.bmm(Xc, K_T32_t[js_t])
                ub = torch_mod.round(uvw[..., 0] / zc).to(torch_mod.int64)
                vb = torch_mod.round(uvw[..., 1] / zc).to(torch_mod.int64)
                rel_norm = torch_mod.clamp(torch_mod.linalg.norm(rel, dim=2), min=1e-9)
                cos_ang = torch_mod.einsum('bnk,nk->bn', rel, own_t) / (rel_norm * own_norm_t.unsqueeze(0))
                ok_batch = (zc > depth_min) & (ub >= 0) & (ub < w_j) & (vb >= 0) & (vb < h_j) & (cos_ang >= cos_min)

                ub_safe = torch_mod.where(ok_batch, ub, zero_idx).clamp(0, w_j - 1)
                vb_safe = torch_mod.where(ok_batch, vb, zero_idx).clamp(0, h_j - 1)
                b_ids = torch_mod.arange(len(js), device=dev, dtype=torch_mod.int64).unsqueeze(1)
                zb_raw = depths_b[b_ids, vb_safe, ub_safe]
                valid_zb = torch_mod.isfinite(zb_raw) & (zb_raw > 0)
                zb_corr = zb_raw * scales_t[js_t].unsqueeze(1)
                r_log = torch_mod.log(zc) - torch_mod.log(zb_corr)
                ok_final = ok_batch & valid_zb & torch_mod.isfinite(r_log) & (r_log.abs() < gate)
                counts = ok_final.sum(dim=1)
                cand_rows = torch_mod.nonzero(counts >= need, as_tuple=False).squeeze(1)
                if cand_rows.numel() == 0:
                    continue
                for b_idx in cand_rows.detach().cpu().tolist():
                    j = int(js[b_idx])
                    idx_ok_t = torch_mod.nonzero(ok_final[b_idx], as_tuple=False).squeeze(1)
                    n_ok = int(idx_ok_t.numel())
                    sel_pos = np.linspace(0, n_ok - 1, min(n_ok, max_samples), dtype=np.int64)
                    sel_idx_t = idx_ok_t[torch_mod.as_tensor(sel_pos, dtype=torch_mod.int64, device=dev)]
                    sel_cpu = sel_idx_t.detach().cpu().numpy()
                    zb_sel_cpu = zb_raw[b_idx, sel_idx_t].detach().cpu().numpy().astype(float)
                    dir_counts[i, j] = n_ok
                    dir_samples[(i, j)] = (ray_cam[sel_cpu], zb_sel_cpu)
                    passed.append(j)
    return passed


def _project_one_to_targets(
    i: int,
    target_indices: list[int],
    frames: list[dict],
    precomputed_rays: list[np.ndarray | None],
    T_w_cam: np.ndarray,
    T_w_cam_R32: np.ndarray,
    T_w_cam_t32: np.ndarray,
    K_all_T32: np.ndarray,
    scales: np.ndarray,
    depth_min: float,
    cos_min: float,
    gate: float,
    need: int,
    max_samples: int,
    dir_counts: np.ndarray,
    dir_samples: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    chunk_size: int = 64,
    device=None,
    torch_state: dict | None = None,
) -> list[int]:
    """Project source frame ``i`` into candidate targets grouped by shape; dispatch to CUDA when active."""
    if torch_state is not None:
        try:
            return _project_one_to_targets_torch(
                i, target_indices, frames, precomputed_rays, T_w_cam, scales,
                depth_min, cos_min, gate, need, max_samples, dir_counts, dir_samples,
                torch_state['torch'], torch_state['dev'],
                torch_state['T_R32'], torch_state['T_t32'], torch_state['K_T32'], torch_state['scales'],
                torch_state['depth_gpu_cache'], chunk_size=chunk_size,
            )
        except RuntimeError:
            torch_state['depth_gpu_cache'].clear()
            if torch_state['dev'].type == 'cuda':
                torch_state['torch'].cuda.empty_cache()
    elif device is not None:
        torch_mod, dev = _resolve_joint_torch_device(device)
        if torch_mod is not None and dev is not None:
            try:
                tmp_state = {
                    'torch': torch_mod,
                    'dev': dev,
                    'T_R32': torch_mod.as_tensor(T_w_cam_R32, dtype=torch_mod.float32, device=dev),
                    'T_t32': torch_mod.as_tensor(T_w_cam_t32, dtype=torch_mod.float32, device=dev),
                    'K_T32': torch_mod.as_tensor(K_all_T32, dtype=torch_mod.float32, device=dev),
                    'scales': torch_mod.as_tensor(scales, dtype=torch_mod.float32, device=dev),
                    'depth_gpu_cache': {},
                }
                return _project_one_to_targets_torch(
                    i, target_indices, frames, precomputed_rays, T_w_cam, scales,
                    depth_min, cos_min, gate, need, max_samples, dir_counts, dir_samples,
                    tmp_state['torch'], tmp_state['dev'],
                    tmp_state['T_R32'], tmp_state['T_t32'], tmp_state['K_T32'], tmp_state['scales'],
                    tmp_state['depth_gpu_cache'], chunk_size=chunk_size,
                )
            except RuntimeError:
                if dev.type == 'cuda':
                    torch_mod.cuda.empty_cache()
    return _project_one_to_targets_numpy(
        i, target_indices, frames, precomputed_rays, T_w_cam, T_w_cam_R32, T_w_cam_t32, K_all_T32,
        scales, depth_min, cos_min, gate, need, max_samples, dir_counts, dir_samples, chunk_size=chunk_size,
    )


def _build_correspondences(
    frames: list[dict],
    X_list: list[np.ndarray],
    c_vec: np.ndarray,
    jc: dict,
    shrink: int = 1,
    precomputed_rays: list[np.ndarray | None] | None = None,
    depth_gpu_cache: dict | None = None,
    device=None,
):
    """Build bidirectional depth correspondences at current ``(X_list, c_vec)``."""
    n = len(frames)
    if n < 2:
        return None, {'total_pairs': 0, 'intra_agent_pairs': 0, 'inter_agent_pairs': 0}

    shrink = max(1, int(shrink))
    cos_min = float(np.cos(np.deg2rad(float(jc['revisit_max_angle_deg']))))
    gate = float(jc['revisit_gate_log'])
    need = int(jc.get('joint_min_shared', jc['revisit_min_shared']))
    depth_min = float(jc['depth_min_m'])
    max_per_frame = int(jc['joint_max_pairs_per_frame'])
    max_cand = int(jc['joint_max_cand_per_frame'])
    max_total_pairs = int(jc['joint_max_total_pairs'])
    max_samples = int(jc['joint_samples_per_pair'])

    if precomputed_rays is None:
        precomputed_rays = _precompute_frame_rays(frames, jc, shrink)
    valid_ray = np.array([r is not None for r in precomputed_rays], dtype=bool)

    # Precompute world camera transforms, centers, z-axes, and bounding spheres for fast culling.
    T_w_cam = np.empty((n, 4, 4), dtype=float)
    scales = np.empty(n, dtype=float)
    c_src_w = np.empty((n, 3), dtype=float)
    r_src_w = np.empty(n, dtype=float)
    c_ext_w = np.empty((n, 3), dtype=float)
    r_ext_w = np.empty(n, dtype=float)
    half_fovs = np.empty(n, dtype=float)
    has_pts = np.zeros(n, dtype=bool)
    z_w = np.empty((n, 3), dtype=float)
    sm_idx_arr = np.array([f['sm_idx'] for f in frames], dtype=int)
    agent_ids = np.array([f['agent_id'] for f in frames], dtype=object)
    K_all = np.stack([f['K'] for f in frames]).astype(np.float32)

    for idx, f in enumerate(frames):
        X = X_list[f['sm_idx']]
        s_m = sim3.scale(X)
        R_m = X[:3, :3] / s_m
        t_m = X[:3, 3]
        R_wc = R_m @ f['R_f']
        t_wc = s_m * (R_m @ f['t_bar_f']) + t_m
        T_wc = np.eye(4, dtype=float)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = t_wc
        T_w_cam[idx] = T_wc
        eff_scale = s_m * float(np.exp(-c_vec[idx]))
        scales[idx] = eff_scale
        b = f['bounds']
        has_pts[idx] = b['has_pts']
        half_fovs[idx] = b['half_fov']
        z_w[idx] = R_wc[:, 2]
        c_src_w[idx] = t_wc + R_wc @ (eff_scale * b['c_cam'])
        r_src_w[idx] = eff_scale * b['r_cam']
        c_ext_w[idx] = t_wc + R_wc @ (eff_scale * b.get('c_ext', np.zeros(3)))
        r_ext_w[idx] = eff_scale * b.get('r_ext', 0.0)

    max_ang_rad = float(np.deg2rad(float(jc['revisit_max_angle_deg'])))
    dir_samples: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    dir_counts = np.zeros((n, n), dtype=np.int32)
    T_w_cam_R32 = T_w_cam[:, :3, :3].astype(np.float32)
    T_w_cam_t32 = T_w_cam[:, :3, 3].astype(np.float32)
    t_w = T_w_cam[:, :3, 3]
    K_all_T32 = K_all.transpose(0, 2, 1)

    cand_undirected: set[tuple[int, int]] = set()
    for i in range(n):
        if not has_pts[i] or not valid_ray[i]:
            continue
        dist_fwd = np.linalg.norm(c_ext_w - c_src_w[i], axis=1)
        dist_rev = np.linalg.norm(c_src_w - c_ext_w[i], axis=1)
        ang_lim = np.minimum(np.pi, half_fovs[i] + half_fovs + max_ang_rad + 0.02)
        mask = (
            has_pts
            & valid_ray
            & (sm_idx_arr != sm_idx_arr[i])
            & (dist_fwd <= r_src_w[i] + r_ext_w + 0.05)
            & (dist_rev <= r_src_w + r_ext_w[i] + 0.05)
            & ((z_w @ z_w[i]) >= np.cos(ang_lim))
        )
        near = np.flatnonzero(mask)
        if not len(near):
            continue
        prox = np.linalg.norm(t_w[near] - t_w[i], axis=1) + 0.5 * np.linalg.norm(c_src_w[near] - c_src_w[i], axis=1)
        same_ag = agent_ids[near] == agent_ids[i]
        chosen: list[int] = []
        for sub_mask in (same_ag, ~same_ag):
            sub_idx = np.flatnonzero(sub_mask)
            if len(sub_idx):
                order = np.lexsort((near[sub_idx], np.round(prox[sub_idx], 9)))
                chosen.extend(near[sub_idx][order[:max_cand]].tolist())
        for j in chosen:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            cand_undirected.add((a, b))

    fwd_targets: dict[int, list[int]] = {}
    for a, b in sorted(cand_undirected):
        fwd_targets.setdefault(a, []).append(b)

    torch_state = None
    torch_mod, dev = _resolve_joint_torch_device(device)
    if torch_mod is not None and dev is not None:
        try:
            cache = depth_gpu_cache if depth_gpu_cache is not None else {}
            torch_state = {
                'torch': torch_mod,
                'dev': dev,
                'T_R32': torch_mod.as_tensor(T_w_cam_R32, dtype=torch_mod.float32, device=dev),
                'T_t32': torch_mod.as_tensor(T_w_cam_t32, dtype=torch_mod.float32, device=dev),
                'K_T32': torch_mod.as_tensor(K_all_T32, dtype=torch_mod.float32, device=dev),
                'scales': torch_mod.as_tensor(scales, dtype=torch_mod.float32, device=dev),
                'depth_gpu_cache': cache,
            }
        except RuntimeError:
            torch_state = None

    rev_targets: dict[int, list[int]] = {}
    for a, bs in fwd_targets.items():
        passed_bs = _project_one_to_targets(
            a, bs, frames, precomputed_rays, T_w_cam, T_w_cam_R32, T_w_cam_t32, K_all_T32,
            scales, depth_min, cos_min, gate, need, max_samples, dir_counts, dir_samples,
            torch_state=torch_state,
        )
        for b in passed_bs:
            rev_targets.setdefault(b, []).append(a)

    for b in sorted(rev_targets):
        _project_one_to_targets(
            b, sorted(rev_targets[b]), frames, precomputed_rays, T_w_cam, T_w_cam_R32, T_w_cam_t32, K_all_T32,
            scales, depth_min, cos_min, gate, need, max_samples, dir_counts, dir_samples,
            torch_state=torch_state,
        )

    # Keep only bidirectional pairs passing >= need both ways, subject to deterministic budgets.
    bidir_ok = (dir_counts >= need) & (dir_counts.T >= need)
    selected_undirected = set()
    for i in range(n):
        partners = np.flatnonzero(bidir_ok[i])
        if not len(partners):
            continue
        partners = sorted(
            partners.tolist(),
            key=lambda j: (-min(int(dir_counts[i, j]), int(dir_counts[j, i])), int(j)),
        )[:max_per_frame]
        for j in partners:
            a, b = (i, j) if i < j else (j, i)
            selected_undirected.add((a, b))

    ordered_pairs = sorted(
        selected_undirected,
        key=lambda ab: (-min(int(dir_counts[ab[0], ab[1]]), int(dir_counts[ab[1], ab[0]])), ab[0], ab[1]),
    )[: max_total_pairs // 2]

    if not ordered_pairs:
        return None, {'total_pairs': 0, 'intra_agent_pairs': 0, 'inter_agent_pairs': 0}

    src_list, dst_list, src_sm_list, dst_sm_list, ray_list, zb_list, w_list = [], [], [], [], [], [], []
    intra_pairs = 0
    inter_pairs = 0
    for a, b in ordered_pairs:
        if frames[a]['agent_id'] == frames[b]['agent_id']:
            intra_pairs += 1
        else:
            inter_pairs += 1
        for i, j in ((a, b), (b, a)):
            rays, zb_raw = dir_samples[(i, j)]
            m_k = len(rays)
            src_list.append(np.full(m_k, i, dtype=np.int32))
            dst_list.append(np.full(m_k, j, dtype=np.int32))
            src_sm_list.append(np.full(m_k, frames[i]['sm_idx'], dtype=np.int32))
            dst_sm_list.append(np.full(m_k, frames[j]['sm_idx'], dtype=np.int32))
            ray_list.append(rays.astype(float))
            zb_list.append(zb_raw.astype(float))
            w_list.append(np.full(m_k, 1.0 / max(m_k, 1), dtype=float))

    src_f = np.concatenate(src_list)
    dst_f = np.concatenate(dst_list)
    corr = {
        'src_f': src_f,
        'dst_f': dst_f,
        'src_sm': np.concatenate(src_sm_list),
        'dst_sm': np.concatenate(dst_sm_list),
        'ray_src': np.vstack(ray_list),
        'z_raw_dst': np.concatenate(zb_list),
        'weight': np.concatenate(w_list),
        'R_fi': np.array([f['R_f'] for f in frames], float)[src_f],
        't_bar_fi': np.array([f['t_bar_f'] for f in frames], float)[src_f],
        'u_fj': np.array([f['R_f'][:, 2] for f in frames], float)[dst_f],
        't_bar_fj': np.array([f['t_bar_f'] for f in frames], float)[dst_f],
        'n_pairs': len(ordered_pairs) * 2,
    }
    stats = {
        'total_pairs': len(ordered_pairs),
        'intra_agent_pairs': intra_pairs,
        'inter_agent_pairs': inter_pairs,
    }
    return corr, stats


def eval_depth_correspondence_terms(
    corr: dict,
    frames: list[dict],
    X_list: list[np.ndarray],
    c_vec: np.ndarray,
    jc: dict,
    jacobians: bool = True,
):
    """Evaluate vectorized depth residual cost, whitened residual vector, and sparse Jacobian blocks.

    Returns ``(cost, whitened_residual, jac_blocks)`` or ``None`` if any projected depth <= 1e-4.
    """
    src_f = corr['src_f']
    dst_f = corr['dst_f']
    src_sm = corr['src_sm']
    dst_sm = corr['dst_sm']
    ray_src = corr['ray_src']
    z_raw_dst = corr['z_raw_dst']
    w_pair = corr['weight']

    R_fi = corr['R_fi'] if 'R_fi' in corr else np.array([f['R_f'] for f in frames], float)[src_f]
    t_bar_fi = corr['t_bar_fi'] if 't_bar_fi' in corr else np.array([f['t_bar_f'] for f in frames], float)[src_f]
    u_fj = corr['u_fj'] if 'u_fj' in corr else np.array([f['R_f'][:, 2] for f in frames], float)[dst_f]
    t_bar_fj = corr['t_bar_fj'] if 't_bar_fj' in corr else np.array([f['t_bar_f'] for f in frames], float)[dst_f]

    # Relative Sim(3) transforms T_ji = inv(X_j) @ X_i for active correspondences only.
    X_arr = np.stack(X_list)
    X_inv = np.stack([sim3.inverse(X) for X in X_list])
    T_ji = np.einsum('kab,kbc->kac', X_inv[dst_sm], X_arr[src_sm])  # (K, 4, 4)

    p_ci = np.exp(-c_vec[src_f])[:, None] * ray_src
    R_p_ci = np.einsum('kij,kj->ki', R_fi, p_ci)
    q_i = R_p_ci + t_bar_fi
    y = np.einsum('kij,kj->ki', T_ji[:, :3, :3], q_i) + T_ji[:, :3, 3]
    z_tilde = np.einsum('kj,kj->k', u_fj, y - t_bar_fj)
    if not np.isfinite(z_tilde).all() or np.any(z_tilde <= 1e-4):
        return None

    r = np.log(z_tilde) - np.log(z_raw_dst) + c_vec[dst_f]
    if not np.isfinite(r).all():
        return None

    lam_d = float(jc['joint_lambda_d'])
    inv_sig = 1.0 / float(jc['joint_sigma_d'])
    delta = float(jc['joint_huber_delta'])
    r_w = inv_sig * r
    abs_rw = np.abs(r_w)
    huber_cost = np.where(abs_rw <= delta, 0.5 * r_w ** 2, delta * (abs_rw - 0.5 * delta))
    total_cost = float(lam_d * np.sum(w_pair * huber_cost))

    huber_w = np.minimum(1.0, delta / np.maximum(abs_rw, 1e-30))
    sqrt_scale = np.sqrt(lam_d * w_pair * huber_w)
    whitened_res = sqrt_scale * r_w

    if not jacobians:
        return total_cost, whitened_res, None

    g_y = u_fj / z_tilde[:, None]
    g_q = np.einsum('kji,kj->ki', T_ji[:, :3, :3], g_y)

    # Derivatives of unscaled r_k wrt right-tangent steps of X_i (7), X_j (7), c_i (1), c_j (1).
    J_Xi = np.empty((len(r), 7), dtype=float)
    J_Xi[:, :3] = g_q
    J_Xi[:, 3:6] = np.cross(q_i, g_q)
    J_Xi[:, 6] = np.einsum('ki,ki->k', g_q, q_i)

    J_Xj = np.empty((len(r), 7), dtype=float)
    J_Xj[:, :3] = -g_y
    J_Xj[:, 3:6] = -np.cross(y, g_y)
    J_Xj[:, 6] = -np.einsum('ki,ki->k', g_y, y)

    J_ci = -np.einsum('ki,ki->k', g_q, R_p_ci)
    J_cj = np.ones(len(r), dtype=float)

    row_scale = sqrt_scale * inv_sig
    return total_cost, whitened_res, {
        'J_Xi': J_Xi * row_scale[:, None],
        'J_Xj': J_Xj * row_scale[:, None],
        'J_ci': J_ci * row_scale,
        'J_cj': J_cj * row_scale,
    }


def _evaluate_total_system(
    active_graph,
    sm_ids: list[str],
    free_sm: list[bool],
    frames: list[dict],
    X_list: list[np.ndarray],
    c_vec: np.ndarray,
    active_c_indices: np.ndarray,
    corr: dict,
    jc: dict,
    lock_poses: bool,
    jacobians: bool = True,
):
    """Assemble full objective cost, residual vector, and sparse Jacobian CSR matrix."""
    n_sm = len(sm_ids)
    sm_offsets = {}
    n_pose_vars = 0
    if not lock_poses:
        for m_idx, sid in enumerate(sm_ids):
            if free_sm[m_idx]:
                sm_offsets[sid] = n_pose_vars
                n_pose_vars += 7

    c_col_lut = np.full(len(frames), -1, dtype=np.int32)
    if len(active_c_indices):
        c_col_lut[active_c_indices] = n_pose_vars + np.arange(len(active_c_indices), dtype=np.int32)
    sm_off_lut = np.full(n_sm, -1, dtype=np.int32)
    for m_idx, sid in enumerate(sm_ids):
        if sid in sm_offsets:
            sm_off_lut[m_idx] = sm_offsets[sid]
    c_col_map = {int(f_idx): int(c_col_lut[int(f_idx)]) for f_idx in active_c_indices}
    n_vars = n_pose_vars + len(active_c_indices)

    rows, cols, data, residuals = [], [], [], []
    row_cursor = 0

    # 1. Graph factors E_graph(X).
    nodes_dict = {sid: X_list[m] for m, sid in enumerate(sm_ids)}
    graph_cost = 0.0
    for factor in active_graph.factors:
        val, res, blocks = factor.linearize(nodes_dict, jacobians=(jacobians and not lock_poses))
        graph_cost += float(val)
        if not lock_poses:
            residuals.append(res)
            if jacobians:
                for key, block in blocks.items():
                    if key in sm_offsets:
                        rr, cc = np.indices((len(res), 7))
                        rows.append((rr + row_cursor).ravel())
                        cols.append((cc + sm_offsets[key]).ravel())
                        data.append(block.ravel())
            row_cursor += len(res)

    # 2. Depth consistency residual terms.
    d_res = eval_depth_correspondence_terms(corr, frames, X_list, c_vec, jc, jacobians=jacobians)
    if d_res is None:
        return None
    depth_cost, d_vec, jac_blocks = d_res
    k_len = len(d_vec)
    residuals.append(d_vec)
    if jacobians:
        k_rows = np.arange(k_len, dtype=np.int32) + row_cursor
        if not lock_poses:
            src_off = sm_off_lut[corr['src_sm']]
            vi = np.flatnonzero(src_off >= 0)
            if len(vi):
                rows.append(np.repeat(k_rows[vi], 7))
                cols.append((src_off[vi, None] + np.arange(7, dtype=np.int32)[None, :]).ravel())
                data.append(jac_blocks['J_Xi'][vi].ravel())
            dst_off = sm_off_lut[corr['dst_sm']]
            vj = np.flatnonzero(dst_off >= 0)
            if len(vj):
                rows.append(np.repeat(k_rows[vj], 7))
                cols.append((dst_off[vj, None] + np.arange(7, dtype=np.int32)[None, :]).ravel())
                data.append(jac_blocks['J_Xj'][vj].ravel())

        rows.append(k_rows)
        cols.append(c_col_lut[corr['src_f']])
        data.append(jac_blocks['J_ci'])
        rows.append(k_rows)
        cols.append(c_col_lut[corr['dst_f']])
        data.append(jac_blocks['J_cj'])
    row_cursor += k_len

    # 3. Finite prior on log-corrections c_f for active frames.
    lam_c = float(jc['joint_lambda_c'])
    inv_sig_c = 1.0 / float(jc['joint_sigma_c'])
    c_act = c_vec[active_c_indices]
    prior_cost = float(0.5 * lam_c * np.sum((c_act * inv_sig_c) ** 2))
    if lam_c > 0.0 and len(active_c_indices) > 0:
        w_p = float(np.sqrt(lam_c) * inv_sig_c)
        residuals.append(w_p * c_act)
        if jacobians:
            p_rows = np.arange(len(active_c_indices), dtype=np.int32) + row_cursor
            rows.append(p_rows)
            cols.append(c_col_lut[active_c_indices])
            data.append(np.full(len(active_c_indices), w_p, dtype=float))
        row_cursor += len(active_c_indices)

    total_cost = float(graph_cost + depth_cost + prior_cost)
    res_vec = np.concatenate(residuals) if residuals else np.empty(0, dtype=float)
    J_csr = None
    if jacobians:
        J_csr = coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(row_cursor, n_vars),
        ).tocsr()

    return {
        'total_cost': total_cost,
        'graph_cost': float(graph_cost),
        'depth_cost': float(depth_cost),
        'prior_cost': float(prior_cost),
        'residual': res_vec,
        'J': J_csr,
        'sm_offsets': sm_offsets,
        'c_col_map': c_col_map,
    }


def optimize_joint_pose_depth(
    active_graph,
    gauge_node: str,
    placed_submaps: list[dict],
    local_poses: dict[str, np.ndarray],
    cfg: dict | None = None,
    lock_poses: bool = False,
):
    """Jointly optimize 7-DoF submap poses ``X`` and per-image log-depth corrections ``c``.

    Returns ``dict(poses={sm_id: 4x4}, log_corrections={sm_id: np.ndarray}, stats=dict,
    frame_keys=dict, shared_frame_ids=int)``.
    """
    jc = _validate_joint_cfg(cfg or {})
    sm_ids = [sm['id'] for sm in placed_submaps]
    if not sm_ids or active_graph is None:
        return {
            'poses': {sm['id']: np.asarray(active_graph.nodes[sm['id']], float) for sm in placed_submaps} if active_graph else {},
            'log_corrections': {sm['id']: np.zeros(len(sm['depth']), dtype=float) for sm in placed_submaps},
            'stats': {
                'status': 'no_support',
                'lock_poses': bool(lock_poses),
                'fallback_triggered': False,
                'fallback_reason': 'no_submaps',
                'total_pairs': 0,
                'intra_agent_pairs': 0,
                'inter_agent_pairs': 0,
            },
            'frame_keys': {sm['id']: list(sm.get('frame_ids') or []) for sm in placed_submaps},
            'shared_frame_id_count': 0,
        }

    frames, sm_id_to_idx, sm_frame_ranges, shrink, shared_frame_count = _prepare_frames(
        placed_submaps, local_poses, jc
    )
    X_init = [sim3.validate(active_graph.nodes[sid]) for sid in sm_ids]
    free_sm = [bool(active_graph.free.get(sid, sid != gauge_node)) for sid in sm_ids]
    c_init = np.zeros(len(frames), dtype=float)

    X_best = [X.copy() for X in X_init]
    c_best = c_init.copy()

    outer_iters = int(jc['joint_outer_iters'])
    inner_iters = int(jc['joint_inner_iters'])
    max_abs_c = float(jc['joint_max_abs_c'])
    min_scale = float(jc['joint_min_scale'])
    max_scale = float(jc['joint_max_scale'])

    precomputed_rays = _precompute_frame_rays(frames, jc, shrink)
    depth_gpu_cache: dict = {}
    try:
        corr_init, pair_stats = _build_correspondences(
            frames, X_best, c_best, jc, shrink=shrink,
            precomputed_rays=precomputed_rays, depth_gpu_cache=depth_gpu_cache,
        )
        if corr_init is None:
            return {
                'poses': {sid: X.copy() for sid, X in zip(sm_ids, X_init)},
                'log_corrections': {sid: c_init[lo:hi].copy() for sid, (lo, hi) in sm_frame_ranges.items()},
                'stats': {
                    'status': 'no_support',
                    'lock_poses': bool(lock_poses),
                    'fallback_triggered': False,
                    'fallback_reason': 'no_depth_overlap',
                    'total_pairs': 0,
                    'intra_agent_pairs': 0,
                    'inter_agent_pairs': 0,
                    'total_correspondences': 0,
                    'active_depth_vars': 0,
                    'pose_vars': 0 if lock_poses else sum(7 for f in free_sm if f),
                    'outer_iterations_run': 0,
                    'shrink': shrink,
                    'shared_frame_id_count': int(shared_frame_count),
                },
                'frame_keys': {sm['id']: list(sm.get('frame_ids') or []) for sm in placed_submaps},
                'shared_frame_id_count': int(shared_frame_count),
            }

        fallback_triggered = False
        fallback_reason = None
        initial_cost = None
        initial_graph_cost = None
        initial_depth_cost = None
        final_cost = None
        final_graph_cost = None
        final_depth_cost = None
        last_pair_stats = pair_stats
        last_corr_len = int(len(corr_init['src_f']))
        last_active_vars = 0
        outer_run = 0

        for outer in range(outer_iters):
            if outer == 0:
                corr, pstats = corr_init, pair_stats
            else:
                corr, pstats = _build_correspondences(
                    frames, X_best, c_best, jc, shrink=shrink,
                    precomputed_rays=precomputed_rays, depth_gpu_cache=depth_gpu_cache,
                )
            if corr is None:
                break
            outer_run += 1
            last_pair_stats = pstats
            last_corr_len = int(len(corr['src_f']))
            active_c = np.unique(np.concatenate([corr['src_f'], corr['dst_f']]))
            last_active_vars = int(len(active_c))

            X_cur = [X.copy() for X in X_best]
            c_cur = c_best.copy()
            damping = 1e-3

            for inner in range(inner_iters):
                sys_cur = _evaluate_total_system(
                    active_graph, sm_ids, free_sm, frames, X_cur, c_cur, active_c, corr, jc, lock_poses, jacobians=True
                )
                if sys_cur is None or not np.isfinite(sys_cur['total_cost']):
                    fallback_triggered = True
                    fallback_reason = 'nonfinite_or_negative_depth_in_system'
                    break
                if initial_cost is None:
                    initial_cost = sys_cur['total_cost']
                    initial_graph_cost = sys_cur['graph_cost']
                    initial_depth_cost = sys_cur['depth_cost']

                J = sys_cur['J']
                r_vec = sys_cur['residual']
                H = (J.T @ J).tocsc()
                g = np.asarray(J.T @ r_vec, dtype=float)
                if len(g) == 0 or np.linalg.norm(g, ord=np.inf) < 1e-7:
                    final_cost = sys_cur['total_cost']
                    final_graph_cost = sys_cur['graph_cost']
                    final_depth_cost = sys_cur['depth_cost']
                    break
                diag_h = np.maximum(H.diagonal(), 1e-8)

                accepted_step = False
                for _ in range(10):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('error', MatrixRankWarning)
                            delta = spsolve(H + diags(damping * diag_h), -g)
                    except Exception:
                        damping *= 10.0
                        continue
                    if not np.isfinite(delta).all():
                        damping *= 10.0
                        continue

                    # Retract trial state.
                    try:
                        X_trial = []
                        for m_idx, sid in enumerate(sm_ids):
                            if not lock_poses and sid in sys_cur['sm_offsets']:
                                off = sys_cur['sm_offsets'][sid]
                                X_new = sim3.validate(X_cur[m_idx] @ sim3.exp(delta[off:off + 7]))
                                s_new = sim3.scale(X_new)
                                if not (min_scale <= s_new <= max_scale):
                                    raise ValueError('scale out of bounds')
                                X_trial.append(X_new)
                            else:
                                X_trial.append(X_cur[m_idx].copy())
                        c_trial = c_cur.copy()
                        for f_idx, col in sys_cur['c_col_map'].items():
                            c_trial[f_idx] = float(np.clip(c_cur[f_idx] + delta[col], -max_abs_c, max_abs_c))
                    except (ValueError, np.linalg.LinAlgError, OverflowError):
                        damping *= 10.0
                        continue

                    sys_trial = _evaluate_total_system(
                        active_graph, sm_ids, free_sm, frames, X_trial, c_trial, active_c, corr, jc, lock_poses, jacobians=False
                    )
                    if sys_trial is None or not np.isfinite(sys_trial['total_cost']):
                        damping *= 10.0
                        continue

                    trial_cost = sys_trial['total_cost']
                    if trial_cost < sys_cur['total_cost']:
                        X_cur = X_trial
                        c_cur = c_trial
                        X_best = [X.copy() for X in X_cur]
                        c_best = c_cur.copy()
                        final_cost = trial_cost
                        final_graph_cost = sys_trial['graph_cost']
                        final_depth_cost = sys_trial['depth_cost']
                        damping = max(damping * 0.3, 1e-12)
                        accepted_step = True
                        break
                    damping *= 10.0

                if not accepted_step:
                    if final_cost is None:
                        final_cost = sys_cur['total_cost']
                        final_graph_cost = sys_cur['graph_cost']
                        final_depth_cost = sys_cur['depth_cost']
                    break
                if sys_cur['total_cost'] - final_cost < 1e-8 * max(1.0, sys_cur['total_cost']):
                    break

            if fallback_triggered:
                break
    finally:
        if depth_gpu_cache:
            depth_gpu_cache.clear()
            torch_mod, dev = _resolve_joint_torch_device()
            if torch_mod is not None and dev is not None and dev.type == 'cuda':
                torch_mod.cuda.empty_cache()

    # Verify gauge preservation & finiteness of best state.
    gauge_idx = sm_id_to_idx[gauge_node]
    if not np.allclose(X_best[gauge_idx], X_init[gauge_idx], atol=1e-12):
        fallback_triggered = True
        fallback_reason = 'gauge_drift'
        X_best = [X.copy() for X in X_init]
        c_best = c_init.copy()

    if final_cost is None:
        final_cost = initial_cost
        final_graph_cost = initial_graph_cost
        final_depth_cost = initial_depth_cost

    # Compute pose deltas relative to initialization.
    pose_deltas_m = []
    pose_deltas_deg = []
    for X0, X1 in zip(X_init, X_best):
        xi = sim3.log(sim3.inverse(X0) @ X1)
        pose_deltas_m.append(float(np.linalg.norm(xi[:3])))
        pose_deltas_deg.append(float(np.degrees(np.linalg.norm(xi[3:6]))))

    status = 'fallback' if fallback_triggered else 'completed'
    return {
        'poses': {sid: X.copy() for sid, X in zip(sm_ids, X_best)},
        'log_corrections': {sid: c_best[lo:hi].copy() for sid, (lo, hi) in sm_frame_ranges.items()},
        'stats': {
            'status': status,
            'lock_poses': bool(lock_poses),
            'fallback_triggered': bool(fallback_triggered),
            'fallback_reason': fallback_reason,
            'initial_cost': initial_cost,
            'final_cost': final_cost,
            'graph_cost_initial': initial_graph_cost,
            'graph_cost_final': final_graph_cost,
            'depth_cost_initial': initial_depth_cost,
            'depth_cost_final': final_depth_cost,
            'pose_delta_max_m': float(max(pose_deltas_m)) if pose_deltas_m else 0.0,
            'pose_delta_max_deg': float(max(pose_deltas_deg)) if pose_deltas_deg else 0.0,
            'c_abs_median': float(np.median(np.abs(c_best))) if len(c_best) else 0.0,
            'c_abs_max': float(np.max(np.abs(c_best))) if len(c_best) else 0.0,
            'total_pairs': int(last_pair_stats['total_pairs']),
            'intra_agent_pairs': int(last_pair_stats['intra_agent_pairs']),
            'inter_agent_pairs': int(last_pair_stats['inter_agent_pairs']),
            'total_correspondences': int(last_corr_len),
            'active_depth_vars': int(last_active_vars),
            'pose_vars': 0 if lock_poses else sum(7 for f in free_sm if f),
            'outer_iterations_run': int(outer_run),
            'shrink': shrink,
            'shared_frame_id_count': int(shared_frame_count),
        },
        'frame_keys': {sm['id']: list(sm.get('frame_ids') or []) for sm in placed_submaps},
        'shared_frame_id_count': int(shared_frame_count),
    }
