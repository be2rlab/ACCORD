"""Shared visual-geometric verification for intra-agent loop closure and inter-agent registration."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

VERIFIER_VERSION = 'accord.pnp_xfeat.v1'

DEFAULT_MATCHING_CFG = {
    'loop_min_matches': 50,
    'loop_min_inliers': 30,
    'loop_min_inlier_ratio': 0.25,
    'loop_reprojection_px': 2.0,
    'loop_depth_relative_error': 0.2,
    'sparse_max_points': 80,
}


def _reject(reason, matches=0, inliers=0, inlier_ratio=0.0):
    return {
        'accepted': False,
        'reason': reason,
        'matches': int(matches),
        'inliers': int(inliers),
        'inlier_ratio': float(inlier_ratio),
        'verifier_version': VERIFIER_VERSION,
    }


def _build_sim3(rotation_ab, trans_ab, scale_a_over_b):
    T = np.eye(4)
    T[:3, :3] = float(scale_a_over_b) * rotation_ab
    T[:3, 3] = trans_ab
    return T


def verify_pair(feat_a, feat_b, matcher, cfg, depth_tolerance=None, bidirectional=False, max_points=None):
    """Verify a candidate frame pair using 2D-2D feature matches + 3D-2D PnP + depth consistency.

    Returns a dict with ``accepted`` boolean, ``T_a_b`` (SE(3) mapping points from ``b`` to ``a``
    in ``a``'s depth scale), ``scale`` (``z_b / z_a_in_b``), quality metrics, and 3D point pairs.
    """
    settings = dict(DEFAULT_MATCHING_CFG, **(cfg or {}))
    tol = float(settings['loop_depth_relative_error'] if depth_tolerance is None else depth_tolerance)
    max_pts = int(settings['sparse_max_points'] if max_points is None else max_points)

    pairs = np.asarray(matcher.match(feat_a, feat_b), int).reshape(-1, 2)
    matches = len(pairs)
    if matches < int(settings['loop_min_matches']):
        return _reject('too_few_matches', matches=matches)

    query, train = pairs.T
    uv0, uv1 = np.asarray(feat_a['pixels'], float)[query], np.asarray(feat_b['pixels'], float)[train]
    z0, z1 = np.asarray(feat_a['depth'], float)[query], np.asarray(feat_b['depth'], float)[train]
    K0, K1 = np.asarray(feat_a['K'], float), np.asarray(feat_b['K'], float)
    xyz0 = np.column_stack((uv0, np.ones(len(z0)))) @ np.linalg.inv(K0).T * z0[:, None]

    ok, rvec, trans, inliers = cv2.solvePnPRansac(
        xyz0,
        uv1,
        K1,
        None,
        iterationsCount=100,
        reprojectionError=float(settings['loop_reprojection_px']),
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None:
        return _reject('pnp_failed', matches=matches)

    good = inliers.ravel()
    inlier_ratio = float(len(good) / len(xyz0))
    if len(good) < int(settings['loop_min_inliers']) or inlier_ratio < float(settings['loop_min_inlier_ratio']):
        return _reject('insufficient_inliers', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)

    for uv, shape in ((uv0[good], feat_a['shape']), (uv1[good], feat_b['shape'])):
        tiles = np.floor(uv / np.array([shape[1], shape[0]]) * 4).astype(int)
        if len(np.unique(tiles, axis=0)) < 4:
            return _reject('poor_spatial_spread', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)

    rvec, trans = cv2.solvePnPRefineLM(xyz0[good], uv1[good], K1, None, rvec, trans)
    rotation = cv2.Rodrigues(rvec)[0]
    transformed = xyz0[good] @ rotation.T + trans.reshape(3)
    if np.any(transformed[:, 2] <= 0):
        return _reject('negative_transformed_depth', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)

    depth_error = float(np.median(np.abs(transformed[:, 2] - z1[good]) / z1[good]))
    if not np.isfinite(depth_error) or depth_error > tol:
        return _reject('depth_inconsistency', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)

    ratio = float(np.median(z1[good] / transformed[:, 2]))
    if not np.isfinite(ratio) or ratio <= 0:
        return _reject('invalid_depth_ratio', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)
    depth_log_spread = float(1.4826 * np.median(np.abs(np.log(z1[good] / transformed[:, 2]) - np.log(ratio))))
    focal_px = float(0.5 * (K1[0, 0] + K1[1, 1]))

    current_from_old = np.eye(4)
    current_from_old[:3, :3], current_from_old[:3, 3] = rotation, trans.ravel()
    measurement = np.linalg.inv(current_from_old)

    projected, _ = cv2.projectPoints(xyz0[good], rvec, trans, K1, None)
    reproj_err = np.linalg.norm(projected.reshape(-1, 2) - uv1[good], axis=1)
    reprojection_rmse_px = float(np.sqrt(np.mean(reproj_err ** 2)))

    xyz1 = np.column_stack((uv1, np.ones(len(z1)))) @ np.linalg.inv(K1).T * z1[:, None]
    support = good[np.abs(transformed[:, 2] - z1[good]) / z1[good] < tol]
    if len(support) < int(settings['loop_min_inliers']):
        return _reject('insufficient_depth_support', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)
    support = support[np.linspace(0, len(support) - 1, min(len(support), max_pts)).astype(int)]

    if bidirectional:
        rev = verify_pair(feat_b, feat_a, matcher, settings, depth_tolerance=tol, bidirectional=False, max_points=max_pts)
        if not rev['accepted']:
            return _reject('asymmetric_match', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)
        # Compose Sim(3) forward (b->a scaled by 1/ratio) with reverse (a->b scaled by 1/rev_ratio).
        M_ab = _build_sim3(measurement[:3, :3], measurement[:3, 3], 1.0 / ratio)
        M_ba = _build_sim3(rev['T_a_b'][:3, :3], rev['T_a_b'][:3, 3], 1.0 / rev['scale'])
        cycle = M_ab @ M_ba
        cycle_scale = float(np.cbrt(np.linalg.det(cycle[:3, :3])))
        cycle_rot_deg = float(np.degrees(Rotation.from_matrix(cycle[:3, :3] / cycle_scale).magnitude()))
        cycle_trans_m = float(np.linalg.norm(cycle[:3, 3]))
        max_trans = float(settings.get('bidirectional_max_translation_m', 0.5))
        max_rot = float(settings.get('bidirectional_max_rotation_deg', 15.0))
        max_log_scale = float(settings.get('bidirectional_max_log_scale', 0.2))
        if cycle_trans_m > max_trans or cycle_rot_deg > max_rot or abs(np.log(cycle_scale)) > max_log_scale:
            return _reject('asymmetric_match', matches=matches, inliers=len(good), inlier_ratio=inlier_ratio)

    inlier_score = min(1.0, len(good) / max(2.0 * float(settings['loop_min_inliers']), 1.0))
    depth_score = max(0.0, 1.0 - depth_error / max(tol, 1e-6))
    reproj_score = max(0.0, 1.0 - reprojection_rmse_px / max(2.0 * float(settings['loop_reprojection_px']), 1e-6))
    confidence = float(np.clip(0.4 * inlier_ratio + 0.3 * inlier_score + 0.15 * depth_score + 0.15 * reproj_score, 0.0, 1.0))

    return {
        'accepted': True,
        'reason': None,
        'T_a_b': measurement,
        'scale': ratio,
        'matches': int(matches),
        'inliers': int(len(good)),
        'inlier_ratio': inlier_ratio,
        'reprojection_rmse_px': reprojection_rmse_px,
        'depth_error_relative': depth_error,
        'depth_log_spread': depth_log_spread,
        'depth_median_m': float(np.median(z1[good])),
        'baseline_m': float(np.linalg.norm(measurement[:3, 3])),
        'focal_px': focal_px,
        'confidence': confidence,
        'points_a': xyz0[support],
        'points_b': xyz1[support],
        'verifier_version': VERIFIER_VERSION,
    }
