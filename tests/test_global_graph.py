"""Tests for Phase 2 GlobalGraph and 7-DoF Sim3Graph optimization."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from accord.mapper import sim3
from accord.mapper.graph import PointFactor, PoseFactor, ScaleFactor, Sim3Graph
from accord.multi_agent.global_graph import GlobalGraph

POINTS = np.random.default_rng(7).normal(size=(24, 3)) + [0.0, 0.0, 3.0]


def _sim3_matrix(scale=1.0, roll=0.0, pitch=0.0, yaw=0.0, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = scale * Rotation.from_euler('zyx', [yaw, pitch, roll]).as_matrix()
    T[:3, 3] = t
    return T


def _make_agent_index(poses):
    submaps = {}
    for idx, T in enumerate(poses):
        submaps[f'{idx:06d}'] = {
            'timestamp': float(idx),
            'T_odom_submap': T.tolist(),
            'T_map_submap': T.tolist(),
        }
    return {'submaps': submaps}


@pytest.mark.parametrize('factor', [
    PoseFactor('a', 'b', _sim3_matrix(t=(0.8, -0.3, 0.2), roll=0.1, pitch=-0.2, yaw=0.5), np.r_[np.full(3, 0.05), np.full(3, 0.02)], huber_delta=1e6),
    ScaleFactor('a', 'b', 0.15, 0.03, huber_delta=1e6),
    PointFactor('a', 'b', POINTS, 1.05 * POINTS + 0.02, sigma=0.1, sigma_radial=0.1, sigma_lateral=0.01, huber_delta=1e6),
])
def test_sim3_graph_chart_and_retraction_match_finite_differences(factor):
    T = _sim3_matrix(scale=1.2, roll=0.15, pitch=-0.1, yaw=0.4, t=(0.5, -0.3, 0.2))
    for k in range(7):
        step = np.zeros(7)
        step[k] = 1e-5
        np.testing.assert_allclose(Sim3Graph.retract(T, step), T @ sim3.exp(Sim3Graph.chart(T) @ step), atol=1e-10)
    nodes = {'a': T, 'b': _sim3_matrix(scale=0.9, roll=-0.05, pitch=0.1, yaw=-0.2, t=(1.1, 0.2, -0.1))}
    _, _, blocks = factor.linearize(nodes)
    for key in nodes:
        block = blocks[key] @ Sim3Graph.chart(nodes[key])
        for k in range(7):
            step = np.zeros(7)
            step[k] = 1e-6
            plus, minus = dict(nodes), dict(nodes)
            plus[key] = Sim3Graph.retract(nodes[key], step)
            minus[key] = Sim3Graph.retract(nodes[key], -step)
            numeric = (factor.linearize(plus, False)[1] - factor.linearize(minus, False)[1]) / 2e-6
            np.testing.assert_allclose(numeric, block[:, k], atol=1e-6)


def test_sim3_graph_recovers_full_7dof_tilt_and_scale():
    target = _sim3_matrix(scale=1.18, roll=0.12, pitch=-0.09, yaw=0.65, t=(1.2, -0.4, 0.3))
    seen_in_b = ((POINTS - target[:3, 3]) @ (target[:3, :3] / 1.18)) / 1.18

    graph = Sim3Graph()
    graph.add_node('a', np.eye(4), free=False)
    graph.add_node('b', _sim3_matrix(scale=1.0, roll=0.0, pitch=0.0, yaw=0.3, t=(0.9, -0.2, 0.1)))
    graph.add(PointFactor('a', 'b', POINTS, seen_in_b, sigma=0.05, sigma_radial=0.05, sigma_lateral=0.01))
    graph.optimize(max_iterations=30)
    np.testing.assert_allclose(graph.nodes['b'], target, atol=1e-5)


def test_global_graph_handles_disconnected_agent_and_recovers_pose_and_scale():
    T_true_b = _sim3_matrix(scale=1.20, yaw=np.radians(30.0), t=(1.5, -0.8, 0.25))
    poses_a = [_sim3_matrix(t=(0.0, 0.0, 0.0)), _sim3_matrix(t=(1.0, 0.0, 0.0))]
    poses_b = [_sim3_matrix(t=(0.0, 0.0, 0.0)), _sim3_matrix(t=(0.8, 0.0, 0.0))]
    poses_c = [_sim3_matrix(t=(0.0, 0.0, 0.0))]

    # Inter-agent correspondence between robot_01/000000 and robot_02/000000.
    pts_a = POINTS
    pts_b = ((pts_a - T_true_b[:3, 3]) @ (T_true_b[:3, :3] / 1.20)) / 1.20

    gg = GlobalGraph()
    gg.add_agent_run('robot_01', _make_agent_index(poses_a))
    # Initialize robot_02 with noticeable pose/scale perturbation.
    T_noisy_b = _sim3_matrix(scale=1.0, yaw=np.radians(22.0), t=(1.2, -0.5, 0.1))
    gg.add_agent_run('robot_02', _make_agent_index(poses_b), initial_T_G_Ai=T_noisy_b)
    gg.add_agent_run('robot_03', _make_agent_index(poses_c))

    constraint = {
        'source': 'robot_01/000000',
        'target': 'robot_02/000000',
        'T_source_target': T_true_b,
        'scale': 1.0 / 1.20,
        'points_a': pts_a,
        'points_b': pts_b,
    }
    gg.add_inter_agent_constraint(constraint)
    # Adding the exact same constraint twice must be idempotent.
    edge_count_before = len(gg.edges)
    gg.add_inter_agent_constraint(constraint)
    assert len(gg.edges) == edge_count_before

    res = gg.solve('robot_01', dof=5, max_iterations=30)
    assert res['gauge_node'] == 'robot_01/000000'
    assert res['agent_results']['robot_01']['registered'] is True
    assert res['agent_results']['robot_02']['registered'] is True
    assert res['agent_results']['robot_03']['registered'] is False
    assert res['agent_results']['robot_03']['reason'] == 'disconnected_from_gauge'
    assert res['graph_stats']['components'] == 2

    solved_b = res['agent_results']['robot_02']['T_G_Ai']
    np.testing.assert_allclose(solved_b, T_true_b, atol=1e-3)


def test_global_graph_solve_is_deterministic_under_insertion_order():
    T_true_b = _sim3_matrix(scale=1.1, yaw=np.radians(18.0), t=(0.7, 0.4, -0.1))
    pts_a = POINTS
    pts_b = ((pts_a - T_true_b[:3, 3]) @ (T_true_b[:3, :3] / 1.1)) / 1.1
    idx_a = _make_agent_index([_sim3_matrix(), _sim3_matrix(t=(0.5, 0.0, 0.0))])
    idx_b = _make_agent_index([_sim3_matrix(), _sim3_matrix(t=(0.5, 0.0, 0.0))])
    constraint = {
        'source': 'robot_01/000000',
        'target': 'robot_02/000000',
        'T_source_target': T_true_b,
        'scale': 1.0 / 1.1,
        'points_a': pts_a,
        'points_b': pts_b,
    }

    g1 = GlobalGraph()
    g1.add_agent_run('robot_01', idx_a)
    g1.add_agent_run('robot_02', idx_b, initial_T_G_Ai=_sim3_matrix(yaw=np.radians(10.0), t=(0.5, 0.2, 0.0)))
    g1.add_inter_agent_constraint(constraint)
    r1 = g1.solve('robot_01')

    g2 = GlobalGraph()
    g2.add_agent_run('robot_02', idx_b, initial_T_G_Ai=_sim3_matrix(yaw=np.radians(10.0), t=(0.5, 0.2, 0.0)))
    g2.add_agent_run('robot_01', idx_a)
    g2.add_inter_agent_constraint(constraint)
    r2 = g2.solve('robot_01')

    np.testing.assert_allclose(r1['agent_results']['robot_02']['T_G_Ai'], r2['agent_results']['robot_02']['T_G_Ai'], atol=1e-12)
