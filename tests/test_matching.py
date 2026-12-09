"""Tests for Phase 3 shared geometric verification and descriptor persistence."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from accord.mapper.matching import VERIFIER_VERSION, verify_pair
from accord.multi_agent.descriptors import (
    compute_global_descriptor,
    extract_submap_features,
    load_descriptors,
    load_or_extract_agent_descriptors,
    save_descriptors,
)
from test_mapper import K, SHAPE, window


def _feature_from_window(x, t, matcher, mapping, depth=1.0):
    task, pred = window(x, t, depth=depth)
    rgb = pred.processed_images[2]
    pixels, desc = matcher.extract(rgb)
    p = np.rint(pixels).astype(int)
    z = pred.depth[2, p[:, 1], p[:, 0]]
    return {
        'pixels': pixels,
        'descriptors': desc,
        'depth': z,
        'K': K,
        'shape': SHAPE,
    }, task['camera_poses'][2]


def test_verify_pair_succeeds_and_returns_consistent_bidirectional_pose(matcher, mapping):
    feat_a, pose_a = _feature_from_window(10, 0.0, matcher, mapping, depth=1.0)
    feat_b, pose_b = _feature_from_window(12, 1.0, matcher, mapping, depth=1.15)

    res = verify_pair(feat_a, feat_b, matcher, mapping, bidirectional=True)
    assert res['accepted'] is True
    assert res['verifier_version'] == VERIFIER_VERSION
    assert res['inliers'] >= mapping['loop_min_inliers']
    assert res['reprojection_rmse_px'] < 1.0
    assert res['depth_error_relative'] < 0.16
    assert res['scale'] == pytest.approx(1.15, abs=1e-3)
    expected_T = np.linalg.inv(pose_a) @ pose_b
    np.testing.assert_allclose(res['T_a_b'], expected_T, atol=1e-3)


def test_verify_pair_rejects_poor_spread_wrong_depth_and_too_few_matches(matcher, mapping):
    feat_a, _ = _feature_from_window(10, 0.0, matcher, mapping)
    feat_b, _ = _feature_from_window(12, 1.0, matcher, mapping)

    # Disjoint scene -> too few matches.
    feat_far, _ = _feature_from_window(250, 5.0, matcher, mapping)
    assert verify_pair(feat_a, feat_far, matcher, mapping)['reason'] == 'too_few_matches'

    # Clustered keypoints in one corner (< 4 tiles).
    clustered = dict(feat_a)
    mask = (feat_a['pixels'][:, 0] < 30) & (feat_a['pixels'][:, 1] < 24)
    if mask.sum() >= 60:
        clustered['pixels'] = feat_a['pixels'][mask]
        clustered['descriptors'] = feat_a['descriptors'][mask]
        clustered['depth'] = feat_a['depth'][mask]
        assert verify_pair(clustered, feat_b, matcher, mapping)['reason'] == 'poor_spatial_spread'

    # Wildly inconsistent depth in b.
    bad_depth = dict(feat_b, depth=feat_b['depth'].copy())
    bad_depth['depth'][::2] *= 3.0
    rejected = verify_pair(feat_a, bad_depth, matcher, mapping)
    assert rejected['accepted'] is False


def test_descriptors_save_load_and_global_similarity(matcher, mapping, tmp_path):
    feat_a, _ = _feature_from_window(10, 0.0, matcher, mapping)
    feat_b, _ = _feature_from_window(12, 1.0, matcher, mapping)
    feat_far, _ = _feature_from_window(250, 5.0, matcher, mapping)

    g_a = compute_global_descriptor(feat_a['descriptors'])
    g_b = compute_global_descriptor(feat_b['descriptors'])
    g_far = compute_global_descriptor(feat_far['descriptors'])
    assert float(g_a @ g_b) > 0.7
    assert float(g_a @ g_far) < 0.2

    # High-dim descriptor pooling branch (XFeat-like 64-D).
    rng = np.random.default_rng(1)
    hi_a = rng.normal(size=(80, 64)).astype(np.float32)
    hi_b = hi_a + 0.05 * rng.normal(size=(80, 64)).astype(np.float32)
    hi_c = rng.normal(size=(80, 64)).astype(np.float32)
    assert float(compute_global_descriptor(hi_a) @ compute_global_descriptor(hi_b)) > 0.9
    assert abs(float(compute_global_descriptor(hi_a) @ compute_global_descriptor(hi_c))) < 0.5

    # Round-trip save/load & read-only extraction without mutating source agent dir.
    agent_dir = tmp_path / 'agent_run'
    (agent_dir / 'map' / 'submaps').mkdir(parents=True)
    _, pred = window(10, 0.0)
    sm = {
        'depth': pred.depth,
        'conf': pred.conf,
        'rgb': pred.processed_images,
        'intrinsics': pred.intrinsics,
        'poses': np.tile(np.eye(4), (5, 1, 1)),
    }
    np.savez_compressed(agent_dir / 'map' / 'submaps' / '000000.npz', **sm)
    (agent_dir / 'map' / 'map_index.json').write_text(json.dumps({
        'submaps': {'000000': {'file': 'submaps/000000.npz', 'center': 2}},
    }), encoding='utf-8')

    cache_dir = tmp_path / 'session_cache'
    extracted = load_or_extract_agent_descriptors(agent_dir, 'robot_01', matcher, mapping, cache_dir=cache_dir)
    assert not (agent_dir / 'descriptors').exists()
    assert (cache_dir / 'robot_01' / '000000.npz').is_file()
    loaded = load_descriptors(cache_dir / 'robot_01', '000000')
    np.testing.assert_allclose(loaded['global_descriptor'], extracted['000000']['global_descriptor'])
    save_descriptors(tmp_path / 'direct', '000001', extract_submap_features(sm, 2, matcher, mapping))
    assert (tmp_path / 'direct' / '000001.npz').is_file()
