"""Tests for Phase 6 ROS 2 wire protocol, online MultiAgentCoordinator, and correction monotonicity."""
from pathlib import Path
import numpy as np
import pytest
import yaml

from accord.mapper import sim3
from accord.multi_agent.descriptors import compute_global_descriptor
from accord_ros.coordinator import MultiAgentCoordinator
from accord_ros.node import AccordNode
from accord_ros.protocol import (
    decode_agent_correction,
    decode_submap_summary,
    encode_agent_correction,
    encode_submap_summary,
)

K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])
SHAPE = (96, 128)
CELL = 0.02
_DOTS_RAW = np.random.default_rng(0).choice(400 * 96, 1300, replace=False)
DOTS = np.column_stack((_DOTS_RAW % 400 - 100, _DOTS_RAW // 400))


class _DotsMatcher:
    def match(self, a, b):
        if a['descriptors'] is None or b['descriptors'] is None:
            return np.empty((0, 2), int)
        _, ia, ib = np.intersect1d(a['descriptors'][:, 0], b['descriptors'][:, 0], return_indices=True)
        return np.column_stack((ia, ib))


@pytest.fixture
def matcher():
    return _DotsMatcher()


@pytest.fixture
def mapping():
    cfg_path = Path(__file__).resolve().parents[3] / 'config' / 'accord.yaml'
    return yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['mapping']


def _make_summary(session_id, agent_id, run_id, submap_id, column, T_G_Ai=None, id_offset=0):
    s_g = sim3.scale(T_G_Ai) if T_G_Ai is not None else 1.0
    T_inv = sim3.inverse(T_G_Ai) if T_G_Ai is not None else np.eye(4)
    T_G_submap = np.eye(4)
    T_G_submap[0, 3] = column * CELL
    T_Ai_submap = sim3.pose(T_inv @ T_G_submap)

    u = DOTS[:, 0] - column + 64
    seen = np.flatnonzero((u >= 0) & (u < SHAPE[1]))
    pixels = np.column_stack((u[seen], DOTS[seen, 1])).astype(np.float32)
    descriptors = (seen + id_offset)[:, None].astype(np.float32)
    depth = np.full(len(seen), 2.0 / s_g, dtype=np.float32)
    gdesc = compute_global_descriptor(descriptors)

    return {
        'session_id': session_id,
        'agent_id': agent_id,
        'run_id': run_id,
        'submap_id': submap_id,
        'timestamp_ns': 1_000_000_000 + int(submap_id) * 1_000_000_000,
        'T_odom_submap': T_Ai_submap,
        'T_map_submap': T_Ai_submap,
        'path_m': 0.0,
        'K': K,
        'shape': SHAPE,
        'global_descriptor': gdesc,
        'pixels': pixels,
        'descriptors': descriptors,
        'depth': depth,
        'submap_file': f'submaps/{submap_id}.npz',
    }


def test_wire_protocol_round_trip_and_validation():
    summary = _make_summary('live_01', 'robot_01', 'run_01', '000000', column=10)
    raw = encode_submap_summary(**summary)
    decoded = decode_submap_summary(raw)
    assert decoded['agent_id'] == 'robot_01'
    assert decoded['submap_id'] == '000000'
    np.testing.assert_allclose(decoded['T_map_submap'], summary['T_map_submap'])
    np.testing.assert_allclose(decoded['pixels'], summary['pixels'])

    T_G_Ab = sim3.exp(np.array([1.2, -0.5, 0.2, 0.0, 0.0, np.radians(20.0), np.log(1.15)]))
    corr_raw = encode_agent_correction(
        session_id='live_01',
        agent_id='robot_02',
        version=3,
        registered=True,
        T_G_Ai=T_G_Ab,
    )
    corr = decode_agent_correction(corr_raw)
    assert corr['version'] == 3 and corr['registered'] is True
    assert corr['scale'] == pytest.approx(1.15, abs=1e-6)
    np.testing.assert_allclose(corr['T_G_Ai'], T_G_Ab)

    with pytest.raises(ValueError, match='non-finite'):
        encode_submap_summary(**dict(summary, K=np.full((3, 3), np.nan)))

    with pytest.raises(ValueError, match='MAX_KEYPOINTS'):
        encode_submap_summary(
            **dict(
                summary,
                pixels=np.zeros((5000, 2)),
                descriptors=np.zeros((5000, 1)),
                depth=np.ones(5000),
            )
        )


def test_coordinator_incremental_registration_idempotence_and_unregistered_agent(matcher, mapping):
    cfg = dict(mapping, vpr_min_similarity=0.2, vpr_top_k=3)
    coord = MultiAgentCoordinator('live_01', reference_agent_id='robot_01', cfg=cfg, matcher=matcher)

    T_G_Ab_true = sim3.exp(np.array([2.5, -1.5, 0.3, 0.0, 0.0, np.radians(30.0), np.log(1.15)]))

    # Agent 1 publishes 1 submap.
    r1 = coord.ingest_summary(_make_summary('live_01', 'robot_01', 'run_01', '000000', 10))
    assert r1['updated'] is True and r1['version'] == 1
    assert r1['corrections']['robot_01']['registered'] is True

    # Duplicate summary must be idempotent and never bump version.
    r1_dup = coord.ingest_summary(_make_summary('live_01', 'robot_01', 'run_01', '000000', 10))
    assert r1_dup['updated'] is False and r1_dup['version'] == 1

    # Agent 2 publishes 1 overlapping submap -> only 1 constraint (< PCM min_clique_size 2), stays unregistered.
    r2_first = coord.ingest_summary(_make_summary('live_01', 'robot_02', 'run_02', '000000', 12, T_G_Ai=T_G_Ab_true))
    assert r2_first['corrections']['robot_02']['registered'] is False

    # Agent 1 and Agent 2 publish more overlapping submaps -> PCM clique >= 2 forms, Agent 2 registers!
    coord.ingest_summary(_make_summary('live_01', 'robot_01', 'run_01', '000001', 18))
    r2_second = coord.ingest_summary(_make_summary('live_01', 'robot_02', 'run_02', '000001', 20, T_G_Ai=T_G_Ab_true))
    assert r2_second['updated'] is True
    assert r2_second['version'] > r2_first['version']
    assert r2_second['corrections']['robot_02']['registered'] is True
    T_est = r2_second['corrections']['robot_02']['T_G_Ai']
    delta = sim3.log(sim3.inverse(T_G_Ab_true) @ T_est)
    assert np.linalg.norm(delta[:3]) < 0.03
    assert np.degrees(np.linalg.norm(delta[3:6])) < 0.5
    assert abs(delta[6]) < 0.005

    # Agent 3 sees disjoint dot IDs -> remains unregistered with 0 false constraints.
    r3 = coord.ingest_summary(_make_summary('live_01', 'robot_03', 'run_03', '000000', 10, id_offset=5000))
    coord.ingest_summary(_make_summary('live_01', 'robot_03', 'run_03', '000001', 18, id_offset=5000))
    corrs = coord.get_corrections()
    assert corrs['robot_03']['registered'] is False
    assert r3['status']['accepted_constraints'] >= 2


def test_accord_node_correction_enforces_monotonic_version_and_agent_id():
    stub = type('NodeStub', (), {})()
    stub.agent_id = 'robot_01'
    stub.last_correction_version = -1
    stub.latest_agent_correction = None

    assert AccordNode.apply_agent_correction(stub, {'agent_id': 'robot_02', 'version': 1}) is False
    assert AccordNode.apply_agent_correction(stub, {'agent_id': 'robot_01', 'version': 2, 'registered': True}) is True
    assert stub.last_correction_version == 2
    assert AccordNode.apply_agent_correction(stub, {'agent_id': 'robot_01', 'version': 2, 'registered': True}) is False
    assert AccordNode.apply_agent_correction(stub, {'agent_id': 'robot_01', 'version': 1, 'registered': True}) is False
