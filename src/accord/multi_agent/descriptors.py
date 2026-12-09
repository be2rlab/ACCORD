"""Compact local and global feature descriptor extraction and read-only persistence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..mapper.filtering import usable

GLOBAL_DESCRIPTOR_BINS = 2048


def _l2_normalize(vec):
    vec = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def compute_global_descriptor(descriptors):
    """Build a compact L2-normalized global descriptor from local frame descriptors."""
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(GLOBAL_DESCRIPTOR_BINS, dtype=np.float32)
    desc = np.asarray(descriptors, dtype=np.float32)
    if desc.ndim == 1:
        desc = desc[:, None]
    if desc.shape[1] >= 8:
        norms = np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
        unit = desc / norms
        mean_all = unit.mean(axis=0)
        # 4-cell signed partitioning on the first 2 dims (VLAD-lite) avoids positive-orthant collapse.
        b0 = unit[:, 0] >= 0
        b1 = unit[:, 1] >= 0
        parts = [mean_all]
        for m in (b0 & b1, b0 & ~b1, ~b0 & b1, ~b0 & ~b1):
            parts.append(unit[m].mean(axis=0) if np.any(m) else np.zeros(unit.shape[1], dtype=np.float32))
        return _l2_normalize(np.concatenate(parts))
    # Low-dimensional / synthetic ID descriptors (e.g., Dots matcher): deterministic BoW histogram.
    hist = np.zeros(GLOBAL_DESCRIPTOR_BINS, dtype=np.float32)
    for row in desc:
        if len(row) == 1:
            code = (int(round(float(row[0]))) * 2654435761) & 0xFFFFFFFF
        else:
            code = hash(tuple(np.round(row, 3).tolist()))
        hist[code % GLOBAL_DESCRIPTOR_BINS] += 1.0
    return _l2_normalize(hist)


def extract_submap_features(sm, center, matcher, cfg):
    """Extract valid local keypoints, depth, intrinsics, and a global descriptor for ``sm``'s center view."""
    depth = np.asarray(sm['depth'][center], float)
    rgb = np.asarray(sm['rgb'][center])
    K = np.asarray(sm['intrinsics'][center], float)
    shape = tuple(depth.shape)
    pixels, desc = matcher.extract(rgb)
    if desc is None or not len(pixels):
        return {
            'pixels': np.zeros((0, 2), dtype=np.float32),
            'descriptors': None,
            'depth': np.zeros(0, dtype=np.float32),
            'K': K,
            'shape': shape,
            'global_descriptor': compute_global_descriptor(None),
        }

    p = np.rint(pixels).astype(int)
    inside = (p[:, 0] >= 0) & (p[:, 0] < shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < shape[0])
    rows, cols = p[inside, 1], p[inside, 0]
    z = np.full(len(pixels), np.nan)
    conf = np.full(len(pixels), np.nan)
    z[inside] = depth[rows, cols]
    conf[inside] = np.asarray(sm['conf'][center], float)[rows, cols]
    good = inside & np.isfinite(z) & (z > 0)
    if 'valid' in sm:
        good[inside] &= np.asarray(sm['valid'][center], bool)[rows, cols]
    else:
        sky = sm['sky'][center] if 'sky' in sm else None
        good[inside] &= usable(depth, cfg, sky, sm['conf'][center])[rows, cols]
    with np.errstate(invalid='ignore'):
        good &= np.isfinite(conf) & (conf > 0)

    kept_pixels = np.asarray(pixels[good], dtype=np.float32)
    kept_desc = np.asarray(desc[good], dtype=np.float32)
    kept_depth = np.asarray(z[good], dtype=np.float32)
    return {
        'pixels': kept_pixels,
        'descriptors': kept_desc if len(kept_pixels) else None,
        'depth': kept_depth,
        'K': K,
        'shape': shape,
        'global_descriptor': compute_global_descriptor(kept_desc if len(kept_pixels) else None),
    }


def save_descriptors(desc_dir, submap_id, feat):
    """Persist one submap's descriptor kit atomically under ``desc_dir``."""
    desc_dir = Path(desc_dir)
    desc_dir.mkdir(parents=True, exist_ok=True)
    path = desc_dir / f'{submap_id}.npz'
    tmp = desc_dir / f'{submap_id}.tmp.npz'
    desc_arr = feat['descriptors'] if feat.get('descriptors') is not None else np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(
        tmp,
        pixels=np.asarray(feat['pixels'], dtype=np.float32),
        descriptors=np.asarray(desc_arr, dtype=np.float32),
        depth=np.asarray(feat['depth'], dtype=np.float32),
        K=np.asarray(feat['K'], dtype=np.float64),
        shape=np.asarray(feat['shape'], dtype=np.int32),
        global_descriptor=np.asarray(feat['global_descriptor'], dtype=np.float32),
    )
    tmp.replace(path)
    return path


def load_descriptors(desc_dir, submap_id):
    """Load one submap's cached descriptor kit, or return None if missing."""
    path = Path(desc_dir) / f'{submap_id}.npz'
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        desc = archive['descriptors'].copy()
        return {
            'pixels': archive['pixels'].copy(),
            'descriptors': desc if desc.size > 0 else None,
            'depth': archive['depth'].copy(),
            'K': archive['K'].copy(),
            'shape': tuple(int(v) for v in archive['shape'].tolist()),
            'global_descriptor': archive['global_descriptor'].copy(),
        }


def load_or_extract_agent_descriptors(agent_dir, agent_id, matcher, cfg, cache_dir=None):
    """Read precomputed descriptors from ``agent_dir/descriptors`` or extract read-only from submaps."""
    agent_dir = Path(agent_dir)
    index = json.loads((agent_dir / 'map' / 'map_index.json').read_text(encoding='utf-8'))
    src_desc_dir = agent_dir / 'descriptors'
    cache_agent_dir = Path(cache_dir) / agent_id if cache_dir is not None else None
    out = {}
    for submap_id in sorted(index.get('submaps') or {}):
        entry = index['submaps'][submap_id]
        feat = load_descriptors(src_desc_dir, submap_id)
        if feat is None and cache_agent_dir is not None:
            feat = load_descriptors(cache_agent_dir, submap_id)
        if feat is None:
            with np.load(agent_dir / 'map' / entry['file'], allow_pickle=False) as archive:
                sm = {k: archive[k].copy() for k in archive.files}
            center = int(entry.get('center', len(sm['depth']) // 2))
            feat = extract_submap_features(sm, center, matcher, cfg)
            if cache_agent_dir is not None:
                save_descriptors(cache_agent_dir, submap_id, feat)
        out[submap_id] = feat
    return out
