"""CPU-vs-GPU projection parity tests for revisit.Agreement and joint_refinement."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from accord.mapper import revisit
from accord.multi_agent import joint_refinement as jr


def _make_synthetic_frames(rng: np.random.Generator, n_frames: int = 8, shapes=None):
    if shapes is None:
        shapes = [(96, 128)] * n_frames
    frames = []
    for i in range(n_frames):
        h, w = shapes[i]
        fx = fy = float(0.9 * max(h, w))
        K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=float)
        yy, xx = np.mgrid[0:h, 0:w]
        depth = (2.8 + 0.35 * ((xx - 0.5 * w) / fx) - 0.20 * ((yy - 0.5 * h) / fy)).astype(np.float32)
        # Inject occasional NaNs and far-depth occlusions to exercise mask filtering.
        bad = rng.random((h, w)) < 0.04
        depth[bad] = np.nan
        occ = rng.random((h, w)) < 0.02
        depth[occ] = 15.0
        T = np.eye(4, dtype=float)
        T[:3, 3] = np.array([0.08 * i, 0.02 * ((-1) ** i), 0.0])
        frames.append((depth, K, T))
    return frames


def _assert_revisit_group_parity(device_name: str):
    rng = np.random.default_rng(123)
    frames = _make_synthetic_frames(rng, n_frames=6)
    depths = np.stack([f[0] for f in frames])
    Ks = np.stack([f[1] for f in frames])
    Ts = np.stack([f[2] for f in frames])
    # Include frame 0 with an odd/even valid point budget.
    src_d, src_K, src_T = frames[0]
    v, u = np.mgrid[2:src_d.shape[0]:3, 2:src_d.shape[1]:3]
    v, u = v.ravel(), u.ravel()
    z = src_d[v, u]
    keep = np.isfinite(z)
    u, v, z = u[keep], v[keep], z[keep].astype(np.float64)
    cam = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(src_K).T * z[:, None]
    X = (cam @ src_T[:3, :3].T + src_T[:3, 3]).astype(np.float32)
    c_i = src_T[:3, 3].astype(np.float32)

    cos_min = float(np.cos(np.deg2rad(35.0)))
    gate = 0.5
    med_np, cnt_np = revisit._project_group_numpy(X, c_i, depths, Ks, Ts, cos_min, gate)
    med_th, cnt_th = revisit._project_group(X, c_i, depths, Ks, Ts, cos_min, gate, device=device_name)

    assert np.all(np.abs(cnt_np - cnt_th) <= 1), f'count diff: {cnt_np} vs {cnt_th}'
    both_valid = np.isfinite(med_np) & np.isfinite(med_th)
    assert np.array_equal(cnt_np >= 50, cnt_th >= 50)
    assert np.allclose(med_np[both_valid], med_th[both_valid], atol=1e-4, rtol=1e-4)

    # Also test target_scales multiplication parity in _project_group_torch.
    tmod, tdev = revisit._resolve_torch_device(device_name)
    assert tmod is not None
    scales = np.linspace(0.92, 1.08, len(depths), dtype=np.float32)
    depths_scaled = depths * scales[:, None, None]
    med_np_s, cnt_np_s = revisit._project_group_numpy(X, c_i, depths_scaled, Ks, Ts, cos_min, gate)
    med_th_s, cnt_th_s = revisit._project_group_torch(
        X, c_i, tmod.as_tensor(depths, dtype=tmod.float32, device=tdev), Ks, Ts, cos_min, gate, tmod, tdev,
        target_scales=scales,
    )
    assert np.all(np.abs(cnt_np_s - cnt_th_s) <= 1)
    assert np.allclose(med_np_s[np.isfinite(med_np_s)], med_th_s[np.isfinite(med_th_s)], atol=1e-4, rtol=1e-4)


def test_revisit_project_group_torch_cpu_parity():
    _assert_revisit_group_parity('torch_cpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_revisit_project_group_cuda_parity():
    _assert_revisit_group_parity('cuda')


def test_revisit_agreement_end_to_end_cpu_vs_device(monkeypatch):
    rng = np.random.default_rng(77)
    frames = _make_synthetic_frames(rng, n_frames=6, shapes=[(96, 128)] * 4 + [(112, 144)] * 2)
    submaps = []
    for m in range(3):
        sl = slice(2 * m, 2 * m + 2)
        sub_frames = frames[sl]
        submaps.append({
            'id': f'ag{m % 2}/00000{m}',
            'agent_id': f'ag{m % 2}',
            'depth': np.stack([f[0] for f in sub_frames]),
            'conf': np.ones((2, *sub_frames[0][0].shape), dtype=np.float32),
            'intrinsics': np.stack([f[1] for f in sub_frames]),
            'poses': np.stack([f[2] for f in sub_frames]),
        })
    cfg = {
        'depth_min_m': 0.15,
        'depth_max_m': 20.0,
        'depth_conf_quantile': 0.0,
        'revisit_step': 3,
        'revisit_max_angle_deg': 35.0,
        'revisit_gate_log': 0.5,
        'revisit_min_shared': 40,
        'revisit_prior_pairs': 1.0,
        'revisit_huber': 1.5,
    }

    def _run_agr(dev_env: str):
        monkeypatch.setenv('ACCORD_REVISIT_DEVICE', dev_env)
        agr = revisit.Agreement(cfg, shrink=1, shared_only=True, pair_scope='all')
        try:
            for sm in submaps:
                agr.place(sm['id'], np.eye(4), 1.02 if sm['agent_id'] == 'ag1' else 1.0, sm, group=sm['agent_id'])
            return agr.corrections(), agr.rejected(0.25), agr.pair_counts()
        finally:
            agr.clear_gpu_cache()

    corr_np, rej_np, cnt_np = _run_agr('cpu')
    dev_target = 'cuda' if torch.cuda.is_available() else 'torch_cpu'
    corr_th, rej_th, cnt_th = _run_agr(dev_target)
    assert cnt_np == cnt_th
    assert rej_np == rej_th
    for k in corr_np:
        assert np.allclose(corr_np[k][0], corr_th[k][0], atol=1e-4, rtol=1e-4)
        assert np.array_equal(corr_np[k][1], corr_th[k][1])


def test_joint_refinement_correspondence_parity(monkeypatch):
    rng = np.random.default_rng(99)
    raw_frames = _make_synthetic_frames(rng, n_frames=6, shapes=[(96, 128)] * 4 + [(112, 144)] * 2)
    submaps = []
    local_poses = {}
    X_list = []
    for m in range(3):
        sl = slice(2 * m, 2 * m + 2)
        sub_frames = raw_frames[sl]
        sid = f'ag{m % 2}/00000{m}'
        submaps.append({
            'id': sid,
            'agent_id': f'ag{m % 2}',
            'depth': np.stack([f[0] for f in sub_frames]),
            'conf': np.ones((2, *sub_frames[0][0].shape), dtype=np.float32),
            'intrinsics': np.stack([f[1] for f in sub_frames]),
            'poses': np.stack([f[2] for f in sub_frames]),
            'frame_ids': [f'ag{m % 2}/f{2 * m}', f'ag{m % 2}/f{2 * m + 1}'],
        })
        local_poses[sid] = np.eye(4, dtype=float)
        X_list.append(np.eye(4, dtype=float))

    jc = jr._validate_joint_cfg({'depth_conf_quantile': 0.0, 'revisit_step': 3, 'revisit_min_shared': 40, 'joint_shrink': 1})
    frames, _, _, shrink, _ = jr._prepare_frames(submaps, local_poses, jc)
    rays = jr._precompute_frame_rays(frames, jc, shrink)
    c0 = np.zeros(len(frames), dtype=float)

    monkeypatch.setenv('ACCORD_JOINT_DEVICE', 'cpu')
    corr_np, stats_np = jr._build_correspondences(frames, X_list, c0, jc, shrink=shrink, precomputed_rays=rays)

    dev_target = 'cuda' if torch.cuda.is_available() else 'torch_cpu'
    monkeypatch.setenv('ACCORD_JOINT_DEVICE', dev_target)
    gpu_cache = {}
    corr_th, stats_th = jr._build_correspondences(
        frames, X_list, c0, jc, shrink=shrink, precomputed_rays=rays, depth_gpu_cache=gpu_cache
    )
    assert stats_np['total_pairs'] == stats_th['total_pairs'] > 0
    assert np.array_equal(corr_np['src_f'], corr_th['src_f'])
    assert np.array_equal(corr_np['dst_f'], corr_th['dst_f'])
    cost_np, res_np, _ = jr.eval_depth_correspondence_terms(corr_np, frames, X_list, c0, jc, jacobians=False)
    cost_th, res_th, _ = jr.eval_depth_correspondence_terms(corr_th, frames, X_list, c0, jc, jacobians=False)
    assert abs(cost_np - cost_th) <= 1e-3
    assert abs(float(np.mean(np.abs(res_np))) - float(np.mean(np.abs(res_th)))) <= 1e-3
