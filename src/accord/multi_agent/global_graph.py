"""Global Sim(3) multi-agent pose graph with connected-component gauge handling."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from ..mapper import sim3
from ..mapper.graph import Graph, PointFactor, PoseFactor, ScaleFactor, Sim3Graph

DEFAULT_GRAPH_CFG = {
    'odometry_sigma_floor_m': 0.02,
    'odometry_sigma_floor_deg': 0.5,
    'odometry_drift_m_per_m': 0.005,
    'odometry_drift_deg_per_m': 0.5,
    'sparse_sigma_m': 0.10,
    'sparse_sigma_radial': 0.10,
    'sparse_sigma_lateral': 0.01,
    'scale_sigma_log': 0.03,
    'anchor_graph_sigma': 0.01,
    'loop_sigma_m': 0.25,
    'loop_sigma_deg': 5.0,
    'loop_scale_relative_error': 0.10,
}


def global_id(agent_id, submap_id):
    return f'{agent_id}/{submap_id}'


def split_global_id(gid):
    agent_id, sep, submap_id = gid.partition('/')
    if not sep or not agent_id or not submap_id:
        raise ValueError(f'invalid global submap id: {gid!r}')
    return agent_id, submap_id


def edge_content_hash(edge):
    """Return a deterministic SHA-256 hash of an edge's endpoints, kind, provenance, and payload."""
    payload = {
        'a': edge['a'],
        'b': edge['b'],
        'kind': edge['kind'],
        'provenance': edge['provenance'],
    }
    if edge['kind'] == 'odometry':
        payload['measurement'] = np.round(np.asarray(edge['measurement'], float), 9).tolist()
        payload['sigmas'] = np.round(np.asarray(edge['sigmas'], float), 9).tolist()
    elif edge['kind'] == 'scale':
        payload['log_ratio'] = round(float(edge['log_ratio']), 9)
        payload['sigma_log'] = round(float(edge['sigma_log']), 9)
    elif edge['kind'] == 'points':
        payload['points_a'] = np.round(np.asarray(edge['points_a'], float), 6).tolist()
        payload['points_b'] = np.round(np.asarray(edge['points_b'], float), 6).tolist()
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


class GlobalGraph:
    """Namespaced multi-agent Sim(3) pose graph."""

    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULT_GRAPH_CFG, **(cfg or {}))
        self.nodes = {}
        self.agent_nodes = {}
        self.edges = []
        self._edge_keys = set()

    def _add_edge(self, edge):
        if edge['a'] == edge['b'] or edge['a'] not in self.nodes or edge['b'] not in self.nodes:
            raise ValueError(f"edge references invalid or identical nodes: {edge['a']} -> {edge['b']}")
        digest = edge_content_hash(edge)
        dedup_key = (edge['a'], edge['b'], edge['kind'], edge['provenance'], digest)
        if dedup_key in self._edge_keys:
            return False
        self._edge_keys.add(dedup_key)
        stored = dict(edge, content_hash=digest)
        self.edges.append(stored)
        return True

    def _odometry_sigmas(self, relative):
        span = float(np.linalg.norm(relative[:3, 3]))
        return np.r_[
            np.full(3, max(self.cfg['odometry_sigma_floor_m'], self.cfg['odometry_drift_m_per_m'] * span)),
            np.full(3, np.radians(max(self.cfg['odometry_sigma_floor_deg'], self.cfg['odometry_drift_deg_per_m'] * span))),
        ]

    def add_agent_run(self, agent_id, map_index, local_graph=None, initial_T_G_Ai=None):
        """Register an agent's local submap nodes and intra-agent constraints."""
        submaps = (map_index or {}).get('submaps') or {}
        keys = sorted(submaps)
        if not keys:
            self.agent_nodes.setdefault(agent_id, [])
            return []

        T_init = sim3.validate(initial_T_G_Ai) if initial_T_G_Ai is not None else np.eye(4)
        graph_nodes = (local_graph or {}).get('nodes') or {}
        added_ids = []
        for key in keys:
            entry = submaps[key]
            local_pose = sim3.validate(np.asarray(entry['T_map_submap'], float))
            gid = global_id(agent_id, key)
            self.nodes[gid] = {
                'agent_id': agent_id,
                'submap_id': key,
                'local_pose': local_pose,
                'global_pose': sim3.validate(T_init @ local_pose),
                't': float(entry.get('timestamp', (graph_nodes.get(key) or {}).get('t', 0.0))),
                'path_m': float((graph_nodes.get(key) or {}).get('path_m', 0.0)),
            }
            added_ids.append(gid)
        self.agent_nodes[agent_id] = added_ids

        local_edges = (local_graph or {}).get('edges') or []
        if local_edges:
            for edge in local_edges:
                a, b = global_id(agent_id, edge['a']), global_id(agent_id, edge['b'])
                if a not in self.nodes or b not in self.nodes:
                    continue
                kind = edge['kind']
                if kind == 'odometry':
                    self._add_edge({
                        'a': a,
                        'b': b,
                        'kind': 'odometry',
                        'provenance': 'intra_agent',
                        'measurement': np.asarray(edge['measurement'], float),
                        'sigmas': np.asarray(edge['sigmas'], float),
                    })
                elif kind == 'scale':
                    self._add_edge({
                        'a': a,
                        'b': b,
                        'kind': 'scale',
                        'provenance': 'intra_agent',
                        'log_ratio': float(edge['log_ratio']),
                        'sigma_log': float(edge['sigma_log']),
                    })
                elif kind == 'points':
                    self._add_edge({
                        'a': a,
                        'b': b,
                        'kind': 'points',
                        'provenance': 'intra_agent',
                        'points_a': np.asarray(edge['points_a'], float),
                        'points_b': np.asarray(edge['points_b'], float),
                    })
        else:
            for prev_key, cur_key in zip(keys[:-1], keys[1:]):
                a, b = global_id(agent_id, prev_key), global_id(agent_id, cur_key)
                Ta = sim3.pose(self.nodes[a]['local_pose'])
                Tb = sim3.pose(self.nodes[b]['local_pose'])
                relative = sim3.inverse(Ta) @ Tb
                self._add_edge({
                    'a': a,
                    'b': b,
                    'kind': 'odometry',
                    'provenance': 'intra_agent',
                    'measurement': relative,
                    'sigmas': self._odometry_sigmas(relative),
                })

        anchor_sigma = float(self.cfg['anchor_graph_sigma'])
        first = added_ids[0]
        first_scale = sim3.scale(self.nodes[first]['local_pose'])
        for gid in added_ids[1:]:
            log_ratio = float(np.log(sim3.scale(self.nodes[gid]['local_pose']) / first_scale))
            self._add_edge({
                'a': first,
                'b': gid,
                'kind': 'scale',
                'provenance': 'intra_agent',
                'log_ratio': log_ratio,
                'sigma_log': anchor_sigma,
            })
        return added_ids

    def add_prior_placement(self, reference_node, target_node, T_ref_target, sigmas=None, scale_sigma=0.01):
        """Connect ``target_node`` to ``reference_node`` via a prior Sim(3) constraint."""
        T = sim3.validate(T_ref_target)
        pose_sigmas = np.asarray(sigmas, float) if sigmas is not None else np.r_[np.full(3, 0.01), np.full(3, np.radians(0.5))]
        self._add_edge({
            'a': reference_node,
            'b': target_node,
            'kind': 'odometry',
            'provenance': 'prior',
            'measurement': sim3.pose(T),
            'sigmas': pose_sigmas,
        })
        self._add_edge({
            'a': reference_node,
            'b': target_node,
            'kind': 'scale',
            'provenance': 'prior',
            'log_ratio': float(np.log(sim3.scale(T))),
            'sigma_log': float(scale_sigma),
        })

    def add_inter_agent_constraint(self, constraint):
        """Add an accepted inter-agent Sim(3) constraint to the global graph."""
        src, dst = constraint['source'], constraint['target']
        T = sim3.validate(constraint['T_source_target'])
        scale = float(constraint.get('scale', sim3.scale(T)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'non-positive constraint scale: {scale}')

        points_a = constraint.get('points_a')
        points_b = constraint.get('points_b')
        added_pose = False
        if points_a is not None and points_b is not None and len(points_a) > 0:
            pa = np.asarray(points_a, float)
            pb = np.asarray(points_b, float)
            if pa.shape != pb.shape or pa.ndim != 2 or pa.shape[1] != 3:
                raise ValueError('inter-agent point correspondences must be Nx3')
            self._add_edge({
                'a': src,
                'b': dst,
                'kind': 'points',
                'provenance': 'inter_agent',
                'points_a': pa,
                'points_b': pb,
                'T_source_target': T,
            })
            added_pose = True

        baseline = float(np.linalg.norm(T[:3, 3]))
        pose_sigmas = np.r_[
            np.full(3, float(np.hypot(self.cfg['loop_sigma_m'], self.cfg['loop_scale_relative_error'] * baseline))),
            np.full(3, np.radians(self.cfg['loop_sigma_deg'])),
        ]
        if not added_pose or constraint.get('include_pose_factor', False):
            self._add_edge({
                'a': src,
                'b': dst,
                'kind': 'odometry',
                'provenance': 'inter_agent',
                'measurement': sim3.pose(T),
                'sigmas': pose_sigmas,
                'T_source_target': T,
            })
        self._add_edge({
            'a': src,
            'b': dst,
            'kind': 'scale',
            'provenance': 'inter_agent',
            'log_ratio': float(-np.log(scale)),
            'sigma_log': float(self.cfg['scale_sigma_log']),
        })

    def _build_solver_graph(self, keys, edges, gauge_node, dof):
        graph = Sim3Graph() if dof == 7 else Graph()
        for key in keys:
            graph.add_node(key, self.nodes[key]['global_pose'], free=(key != gauge_node))
        for edge in edges:
            kind = edge['kind']
            if kind == 'points':
                graph.add(PointFactor(
                    edge['a'], edge['b'], edge['points_a'], edge['points_b'],
                    sigma=self.cfg['sparse_sigma_m'],
                    sigma_radial=self.cfg['sparse_sigma_radial'],
                    sigma_lateral=self.cfg['sparse_sigma_lateral'],
                ))
            elif kind == 'scale':
                graph.add(ScaleFactor(edge['a'], edge['b'], edge['log_ratio'], edge['sigma_log']))
            else:
                graph.add(PoseFactor(edge['a'], edge['b'], edge['measurement'], edge['sigmas']))
        return graph

    def _edge_residuals(self):
        trans_errors, rot_errors_deg, scale_errors = [], [], []
        for edge in self.edges:
            if edge['provenance'] != 'inter_agent':
                continue
            a = self.nodes[edge['a']]['global_pose']
            b = self.nodes[edge['b']]['global_pose']
            if edge['kind'] == 'scale':
                actual = np.log(sim3.scale(b)) - np.log(sim3.scale(a))
                scale_errors.append(float(actual - edge['log_ratio']))
            elif edge['kind'] in ('points', 'odometry') and 'T_source_target' in edge:
                expected = sim3.validate(edge['T_source_target'])
                actual_rel = sim3.inverse(a) @ b
                delta = sim3.log(sim3.inverse(expected) @ actual_rel)
                trans_errors.append(float(np.linalg.norm(delta[:3])))
                rot_errors_deg.append(float(np.degrees(np.linalg.norm(delta[3:6]))))
        return {
            'translation_rmse_m': float(np.sqrt(np.mean(np.square(trans_errors)))) if trans_errors else None,
            'rotation_rmse_deg': float(np.sqrt(np.mean(np.square(rot_errors_deg)))) if rot_errors_deg else None,
            'scale_log_rmse': float(np.sqrt(np.mean(np.square(scale_errors)))) if scale_errors else None,
        }

    def initialize_from_constraints(self, reference_agent_id, prior_agents=None):
        """Propagate initial Sim(3) agent transforms via BFS over inter-agent edges before optimization."""
        initialized = {reference_agent_id}
        if prior_agents:
            initialized.update(aid for aid in prior_agents if self.agent_nodes.get(aid))

        queue = [aid for aid in sorted(initialized) if self.agent_nodes.get(aid)]
        inter_edges = sorted(
            (e for e in self.edges if e['provenance'] == 'inter_agent' and 'T_source_target' in e),
            key=lambda e: (e['a'], e['b'], e['content_hash']),
        )
        while queue:
            cur_agent = queue.pop(0)
            for edge in inter_edges:
                a_agent, _ = split_global_id(edge['a'])
                b_agent, _ = split_global_id(edge['b'])
                if a_agent == cur_agent and b_agent not in initialized:
                    T_G_u = self.nodes[edge['a']]['global_pose']
                    T_B_v = self.nodes[edge['b']]['local_pose']
                    T_G_v = T_G_u @ sim3.validate(edge['T_source_target'])
                    T_G_B = sim3.validate(T_G_v @ sim3.inverse(T_B_v))
                    for gid in self.agent_nodes[b_agent]:
                        self.nodes[gid]['global_pose'] = sim3.validate(T_G_B @ self.nodes[gid]['local_pose'])
                    initialized.add(b_agent)
                    queue.append(b_agent)
                elif b_agent == cur_agent and a_agent not in initialized:
                    T_G_v = self.nodes[edge['b']]['global_pose']
                    T_A_u = self.nodes[edge['a']]['local_pose']
                    T_G_u = T_G_v @ sim3.inverse(sim3.validate(edge['T_source_target']))
                    T_G_A = sim3.validate(T_G_u @ sim3.inverse(T_A_u))
                    for gid in self.agent_nodes[a_agent]:
                        self.nodes[gid]['global_pose'] = sim3.validate(T_G_A @ self.nodes[gid]['local_pose'])
                    initialized.add(a_agent)
                    queue.append(a_agent)

    def solve(self, reference_agent_id, dof=5, max_iterations=25, prior_agents=None):
        """Solve the connected component rooted at ``reference_agent_id``'s fixed gauge."""
        if dof not in (5, 7):
            raise ValueError(f'unsupported graph DoF: {dof}')
        ref_nodes = self.agent_nodes.get(reference_agent_id) or []
        if not ref_nodes:
            raise ValueError(f'no valid global gauge for reference agent {reference_agent_id!r}')
        gauge_node = ref_nodes[0]
        self.initialize_from_constraints(reference_agent_id, prior_agents=prior_agents)

        all_keys = sorted(self.nodes)
        sorted_edges = sorted(
            self.edges,
            key=lambda e: (e['a'], e['b'], e['kind'], e['provenance'], e['content_hash']),
        )
        full_graph = self._build_solver_graph(all_keys, sorted_edges, gauge_node, dof)
        components = full_graph.connected_components()
        gauge_component = next((comp for comp in components if gauge_node in comp), set())

        active_keys = sorted(gauge_component)
        active_edges = [e for e in sorted_edges if e['a'] in gauge_component and e['b'] in gauge_component]
        active_graph = self._build_solver_graph(active_keys, active_edges, gauge_node, dof)
        if any(active_graph.free.values()) and active_edges:
            active_graph.optimize(max_iterations=max_iterations)

        for key in active_keys:
            self.nodes[key]['global_pose'] = sim3.validate(active_graph.nodes[key])

        agent_results = {}
        for agent_id in sorted(self.agent_nodes):
            nodes = self.agent_nodes[agent_id]
            if not nodes:
                agent_results[agent_id] = dict(registered=False, reason='agent_has_no_submaps', T_G_Ai=None, scale=None)
                continue
            if not any(nid in gauge_component for nid in nodes):
                agent_results[agent_id] = dict(registered=False, reason='disconnected_from_gauge', T_G_Ai=None, scale=None)
                continue
            first = self.nodes[nodes[0]]
            T_G_Ai = sim3.validate(first['global_pose'] @ sim3.inverse(first['local_pose']))
            agent_results[agent_id] = dict(
                registered=True,
                reason=None,
                T_G_Ai=T_G_Ai,
                scale=float(sim3.scale(T_G_Ai)),
            )

        return dict(
            gauge_node=gauge_node,
            registered_nodes=active_keys,
            agent_results=agent_results,
            graph_stats=dict(
                nodes=len(all_keys),
                active_nodes=len(active_keys),
                edges=len(sorted_edges),
                active_edges=len(active_edges),
                components=len(components),
            ),
            residuals=self._edge_residuals(),
        )
