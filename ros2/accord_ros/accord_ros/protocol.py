"""Versioned compact wire protocol for online ROS 2 multi-agent coordination."""
from __future__ import annotations

import json

import numpy as np

from accord.artifacts import validate_id
from accord.geometry import json_safe
from accord.mapper import sim3

WIRE_SCHEMA = 'accord.multi_agent.wire'
WIRE_SCHEMA_VERSION = 1
MAX_KEYPOINTS = 4096


def _finite_array(value, name, shape=None, ndim=None):
    arr = np.asarray(value, dtype=float)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f'{name} must have ndim={ndim}, got {arr.ndim}')
    if shape is not None and arr.shape != shape:
        raise ValueError(f'{name} must have shape {shape}, got {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} contains non-finite values')
    return arr


def encode_submap_summary(
    *,
    session_id,
    agent_id,
    run_id,
    submap_id,
    timestamp_ns,
    T_odom_submap,
    T_map_submap,
    path_m,
    K,
    shape,
    global_descriptor,
    pixels,
    descriptors,
    depth,
    submap_file=None,
):
    """Serialize a compact submap summary (no dense depth/PointCloud2) as JSON."""
    payload = {
        'schema': WIRE_SCHEMA,
        'schema_version': WIRE_SCHEMA_VERSION,
        'kind': 'submap_summary',
        'session_id': validate_id(session_id, 'session_id'),
        'agent_id': validate_id(agent_id, 'agent_id'),
        'run_id': validate_id(run_id, 'run_id'),
        'submap_id': validate_id(str(submap_id), 'submap_id'),
        'timestamp_ns': int(timestamp_ns),
        'T_odom_submap': sim3.validate(T_odom_submap).tolist(),
        'T_map_submap': sim3.validate(T_map_submap).tolist(),
        'path_m': float(path_m),
        'K': _finite_array(K, 'K', shape=(3, 3)).tolist(),
        'shape': [int(shape[0]), int(shape[1])],
        'global_descriptor': _finite_array(global_descriptor, 'global_descriptor', ndim=1).tolist(),
        'pixels': _finite_array(pixels, 'pixels', ndim=2).tolist() if len(pixels) else [],
        'descriptors': (
            _finite_array(descriptors, 'descriptors', ndim=2).tolist()
            if descriptors is not None and len(descriptors)
            else []
        ),
        'depth': _finite_array(depth, 'depth', ndim=1).tolist() if len(depth) else [],
        'submap_file': submap_file,
    }
    if len(payload['pixels']) > MAX_KEYPOINTS:
        raise ValueError(f'submap_summary exceeds MAX_KEYPOINTS ({MAX_KEYPOINTS})')
    return json.dumps(json_safe(payload), allow_nan=False)


def decode_submap_summary(raw):
    """Parse and validate a serialized submap summary JSON string."""
    data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if data.get('schema') != WIRE_SCHEMA or data.get('schema_version') != WIRE_SCHEMA_VERSION:
        raise ValueError('unsupported wire schema or version')
    if data.get('kind') != 'submap_summary':
        raise ValueError(f'expected submap_summary kind, got {data.get("kind")!r}')

    validate_id(data.get('session_id'), 'session_id')
    validate_id(data.get('agent_id'), 'agent_id')
    validate_id(data.get('run_id'), 'run_id')
    validate_id(data.get('submap_id'), 'submap_id')

    shape = tuple(int(v) for v in data['shape'])
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f'invalid image shape: {shape}')

    pixels = (
        _finite_array(data['pixels'], 'pixels', ndim=2).astype(np.float32)
        if data.get('pixels')
        else np.zeros((0, 2), dtype=np.float32)
    )
    if len(pixels) > MAX_KEYPOINTS:
        raise ValueError(f'submap_summary exceeds MAX_KEYPOINTS ({MAX_KEYPOINTS})')
    if len(pixels) and pixels.shape[1] != 2:
        raise ValueError('pixels must have shape (N, 2)')

    desc_raw = data.get('descriptors')
    descriptors = (
        _finite_array(desc_raw, 'descriptors', ndim=2).astype(np.float32)
        if desc_raw
        else None
    )
    depth = (
        _finite_array(data['depth'], 'depth', ndim=1).astype(np.float32)
        if data.get('depth')
        else np.zeros(0, dtype=np.float32)
    )
    if len(depth) != len(pixels):
        raise ValueError('depth and pixels lengths must match')
    if descriptors is not None and len(descriptors) != len(pixels):
        raise ValueError('descriptors and pixels lengths must match')
    if not np.isfinite(float(data['path_m'])):
        raise ValueError('path_m must be finite')

    return {
        'session_id': data['session_id'],
        'agent_id': data['agent_id'],
        'run_id': data['run_id'],
        'submap_id': data['submap_id'],
        'timestamp_ns': int(data['timestamp_ns']),
        'T_odom_submap': sim3.validate(data['T_odom_submap']),
        'T_map_submap': sim3.validate(data['T_map_submap']),
        'path_m': float(data['path_m']),
        'K': _finite_array(data['K'], 'K', shape=(3, 3)),
        'shape': shape,
        'global_descriptor': _finite_array(data['global_descriptor'], 'global_descriptor', ndim=1).astype(np.float32),
        'pixels': pixels,
        'descriptors': descriptors,
        'depth': depth,
        'submap_file': data.get('submap_file'),
    }


def encode_agent_correction(*, session_id, agent_id, version, registered, T_G_Ai=None, scale=None, reason=None):
    """Serialize an agent global Sim(3) correction message as JSON."""
    validate_id(session_id, 'session_id')
    validate_id(agent_id, 'agent_id')
    ver = int(version)
    if ver < 0:
        raise ValueError('correction version must be non-negative')
    reg = bool(registered)
    validated_T = None
    resolved_scale = None
    if reg:
        validated_T = sim3.validate(T_G_Ai)
        resolved_scale = float(sim3.scale(validated_T) if scale is None else scale)
        if not np.isfinite(resolved_scale) or resolved_scale <= 0:
            raise ValueError('correction scale must be positive and finite')

    payload = {
        'schema': WIRE_SCHEMA,
        'schema_version': WIRE_SCHEMA_VERSION,
        'kind': 'agent_correction',
        'session_id': session_id,
        'agent_id': agent_id,
        'version': ver,
        'registered': reg,
        'T_G_Ai': validated_T.tolist() if validated_T is not None else None,
        'scale': resolved_scale,
        'reason': reason,
    }
    return json.dumps(json_safe(payload), allow_nan=False)


def decode_agent_correction(raw):
    """Parse and validate a serialized agent correction JSON string."""
    data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if data.get('schema') != WIRE_SCHEMA or data.get('schema_version') != WIRE_SCHEMA_VERSION:
        raise ValueError('unsupported wire schema or version')
    if data.get('kind') != 'agent_correction':
        raise ValueError(f'expected agent_correction kind, got {data.get("kind")!r}')

    validate_id(data.get('session_id'), 'session_id')
    validate_id(data.get('agent_id'), 'agent_id')
    version = int(data['version'])
    if version < 0:
        raise ValueError('correction version must be non-negative')
    registered = bool(data['registered'])
    T_G_Ai = sim3.validate(data['T_G_Ai']) if registered else None
    scale = float(data['scale']) if registered else None
    if registered and (not np.isfinite(scale) or scale <= 0):
        raise ValueError('correction scale must be positive and finite')
    return {
        'session_id': data['session_id'],
        'agent_id': data['agent_id'],
        'version': version,
        'registered': registered,
        'T_G_Ai': T_G_Ai,
        'scale': scale,
        'reason': data.get('reason'),
    }
