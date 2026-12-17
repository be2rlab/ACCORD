"""Global Sim(3) multi-agent pose graph with connected-component gauge handling."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from ..mapper import sim3
from ..mapper.graph import Graph, GravityFactor, PointFactor, PoseFactor, ScaleFactor, Sim3Graph, UP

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
    'gravity_prior_deg': 2.0,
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


class RigidSE3Graph(Graph):
    """6-DoF rigid SE(3) pose graph (translation + 3D rotation, unit scale)."""

    DOF = 6
    _CHART = np.eye(7)[:, :6]

    @staticmethod
    def chart(transform):
        return RigidSE3Graph._CHART

    @staticmethod
    def retract(transform, step):
        return transform @ sim3.exp(np.r_[np.asarray(step, float), 0.0])


class GlobalGraph:
    """Namespaced multi-agent Sim(3) pose graph."""

    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULT_GRAPH_CFG, **(cfg or {}))
        self.nodes = {}
        self.agent_nodes = {}
        self.edges = []
        self._edge_keys = set()
        self.last_active_graph = None
        self.last_active_edges = []
        self.last_gauge_node = None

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
        conf = float(constraint.get('confidence', 0.0) or 0.0)
        inliers = int(constraint.get('inliers', 0) or 0)
        point_weight = (
            float(np.clip(0.5 + 1.5 * conf, 0.5, 2.0) * np.clip(np.sqrt(inliers / 100.0), 0.5, 2.5))
            if inliers > 0 and conf > 0.0
            else 1.0
        )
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
                'weight': point_weight,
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
                    weight=float(edge.get('weight', 1.0)),
                ))
            elif kind == 'scale':
                graph.add(ScaleFactor(edge['a'], edge['b'], edge['log_ratio'], edge['sigma_log']))
            else:
                graph.add(PoseFactor(edge['a'], edge['b'], edge['measurement'], edge['sigmas']))
        gravity_deg = self.cfg.get('gravity_prior_deg')
        if dof == 7 and gravity_deg is not None and float(gravity_deg) > 0.0:
            sigma_rad = float(np.radians(float(gravity_deg)))
            for key in keys:
                if key == gauge_node:
                    continue
                r_loc = sim3.pose(self.nodes[key]['local_pose'])[:3, :3]
                graph.add(GravityFactor(key, r_loc.T @ UP, sigma_rad))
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

    def initialize_from_constraints(self, reference_agent_id, prior_agents=None, dof=5):
        """Propagate initial Sim(3) agent transforms via medoid-selected BFS over inter-agent edges."""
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
            candidates_by_agent = {}
            for edge in inter_edges:
                a_agent, _ = split_global_id(edge['a'])
                b_agent, _ = split_global_id(edge['b'])
                if a_agent == cur_agent and b_agent not in initialized:
                    T_G_u = self.nodes[edge['a']]['global_pose']
                    T_B_v = self.nodes[edge['b']]['local_pose']
                    T_G_v = T_G_u @ sim3.validate(edge['T_source_target'])
                    T_cand = sim3.validate(T_G_v @ sim3.inverse(T_B_v))
                    candidates_by_agent.setdefault(b_agent, []).append((edge, T_cand))
                elif b_agent == cur_agent and a_agent not in initialized:
                    T_G_v = self.nodes[edge['b']]['global_pose']
                    T_A_u = self.nodes[edge['a']]['local_pose']
                    T_G_u = T_G_v @ sim3.inverse(sim3.validate(edge['T_source_target']))
                    T_cand = sim3.validate(T_G_u @ sim3.inverse(T_A_u))
                    candidates_by_agent.setdefault(a_agent, []).append((edge, T_cand))

            for other_agent in sorted(candidates_by_agent):
                cand_list = candidates_by_agent[other_agent]
                if len(cand_list) == 1:
                    T_best = cand_list[0][1]
                else:
                    T_inv = [sim3.inverse(t) for _, t in cand_list]
                    best_key = None
                    T_best = cand_list[0][1]
                    for i, (edge_i, T_i) in enumerate(cand_list):
                        dist_sum = 0.0
                        for j in range(len(cand_list)):
                            if i == j:
                                continue
                            delta = sim3.log(T_inv[i] @ cand_list[j][1])
                            dist_sum += (
                                float(np.linalg.norm(delta[:3])) / 0.5
                                + float(np.degrees(np.linalg.norm(delta[3:6]))) / 5.0
                                + float(abs(delta[6])) / 0.05
                            )
                        key = (
                            round(dist_sum, 9),
                            -float(edge_i.get('weight', 1.0)),
                            edge_i['a'],
                            edge_i['b'],
                            edge_i['content_hash'],
                        )
                        if best_key is None or key < best_key:
                            best_key = key
                            T_best = T_i

                if dof == 5:
                    rot = sim3.pose(T_best)[:3, :3]
                    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
                    scale = sim3.scale(T_best)
                    T_yaw = np.eye(4)
                    T_yaw[:3, :3] = scale * sim3.exp(np.r_[0., 0., 0., UP * yaw, 0.])[:3, :3]
                    T_yaw[:3, 3] = T_best[:3, 3]
                    T_best = sim3.validate(T_yaw)

                for gid in self.agent_nodes[other_agent]:
                    self.nodes[gid]['global_pose'] = sim3.validate(T_best @ self.nodes[gid]['local_pose'])
                initialized.add(other_agent)
                queue.append(other_agent)

    def _connected_to_gauge(self, gauge_node, edges):
        neighbours = {k: set() for k in self.nodes}
        for edge in edges:
            if edge['kind'] in ('points', 'odometry'):
                neighbours[edge['a']].add(edge['b'])
                neighbours[edge['b']].add(edge['a'])
        reached, stack = {gauge_node}, [gauge_node]
        while stack:
            cur = stack.pop()
            for nxt in neighbours[cur] - reached:
                reached.add(nxt)
                stack.append(nxt)
        return reached

    def prune_outlier_inter_agent_edges(
        self,
        reference_agent_id,
        max_translation_m=0.8,
        max_rotation_deg=15.0,
        max_log_scale=0.25,
    ):
        """Remove solved inter-agent constraints whose residuals exceed thresholds without disconnecting agents."""
        ref_nodes = self.agent_nodes.get(reference_agent_id) or []
        if not ref_nodes:
            return []
        gauge_node = ref_nodes[0]
        connected_before = self._connected_to_gauge(gauge_node, self.edges)

        offending = {}
        for edge in self.edges:
            if edge['provenance'] != 'inter_agent' or 'T_source_target' not in edge:
                continue
            a_pose = self.nodes[edge['a']]['global_pose']
            b_pose = self.nodes[edge['b']]['global_pose']
            expected = sim3.validate(edge['T_source_target'])
            delta = sim3.log(sim3.inverse(expected) @ (sim3.inverse(a_pose) @ b_pose))
            t_err = float(np.linalg.norm(delta[:3]))
            r_err = float(np.degrees(np.linalg.norm(delta[3:6])))
            s_err = float(abs(delta[6]))
            if t_err > max_translation_m or r_err > max_rotation_deg or s_err > max_log_scale:
                score = (
                    t_err / max(max_translation_m, 1e-6)
                    + r_err / max(max_rotation_deg, 1e-6)
                    + s_err / max(max_log_scale, 1e-6)
                )
                pair = (edge['a'], edge['b'])
                if pair not in offending or score > offending[pair]:
                    offending[pair] = score

        if not offending:
            return []

        remaining = list(self.edges)
        pruned = []
        for pair, _ in sorted(offending.items(), key=lambda kv: (-kv[1], kv[0])):
            trial = [e for e in remaining if not (e['provenance'] == 'inter_agent' and (e['a'], e['b']) == pair)]
            if self._connected_to_gauge(gauge_node, trial) == connected_before:
                remaining = trial
                pruned.append(pair)

        if pruned:
            self.edges = remaining
            self._edge_keys = {(e['a'], e['b'], e['kind'], e['provenance'], e['content_hash']) for e in remaining}
        return pruned

    def _solve_rigid_agent_level(self, reference_agent_id, dof=5, max_iterations=25, prior_agents=None, mode='rigid_se3'):
        """Solve one rigid SE(3) or Sim(3) transform ``T_G_Ai`` per registered agent."""
        ref_nodes = self.agent_nodes.get(reference_agent_id) or []
        if not ref_nodes:
            raise ValueError(f'no valid global gauge for reference agent {reference_agent_id!r}')
        gauge_node = ref_nodes[0]
        self.initialize_from_constraints(reference_agent_id, prior_agents=prior_agents, dof=dof)

        sorted_edges = sorted(
            self.edges,
            key=lambda e: (e['a'], e['b'], e['kind'], e['provenance'], e['content_hash']),
        )
        # Connected components on submaps define which agents have a valid path to the gauge.
        submap_graph = self._build_solver_graph(sorted(self.nodes), sorted_edges, gauge_node, dof)
        components = submap_graph.connected_components()
        gauge_component = next((comp for comp in components if gauge_node in comp), set())
        reg_agents = sorted(
            aid for aid, nids in self.agent_nodes.items()
            if nids and any(nid in gauge_component for nid in nids)
        )

        # Extract initial per-agent T_G_Ai from initialized submap poses.
        init_T_G_Ai = {}
        for aid in reg_agents:
            if aid == reference_agent_id:
                init_T_G_Ai[aid] = np.eye(4, dtype=float)
            else:
                first = self.nodes[self.agent_nodes[aid][0]]
                T_raw = sim3.validate(first['global_pose'] @ sim3.inverse(first['local_pose']))
                if mode == 'rigid_se3':
                    T_raw = sim3.pose(T_raw)
                init_T_G_Ai[aid] = T_raw

        solver = RigidSE3Graph() if mode == 'rigid_se3' else Sim3Graph()
        for aid in reg_agents:
            solver.add_node(aid, init_T_G_Ai[aid], free=(aid != reference_agent_id))

        agent_edges_count = 0
        for edge in sorted_edges:
            if edge['a'] not in gauge_component or edge['b'] not in gauge_component:
                continue
            aid_a, _ = split_global_id(edge['a'])
            aid_b, _ = split_global_id(edge['b'])
            if aid_a == aid_b:
                continue
            Ta_loc = self.nodes[edge['a']]['local_pose']
            Tb_loc = self.nodes[edge['b']]['local_pose']
            kind = edge['kind']
            if kind == 'points':
                pa = np.asarray(edge['points_a'], float) @ Ta_loc[:3, :3].T + Ta_loc[:3, 3]
                pb = np.asarray(edge['points_b'], float) @ Tb_loc[:3, :3].T + Tb_loc[:3, 3]
                solver.add(PointFactor(
                    aid_a, aid_b, pa, pb,
                    sigma=self.cfg['sparse_sigma_m'],
                    sigma_radial=self.cfg['sparse_sigma_radial'],
                    sigma_lateral=self.cfg['sparse_sigma_lateral'],
                    weight=float(edge.get('weight', 1.0)),
                ))
                agent_edges_count += 1
            elif kind == 'odometry':
                meas = sim3.pose(sim3.pose(Ta_loc) @ sim3.validate(edge['measurement']) @ sim3.inverse(sim3.pose(Tb_loc)))
                solver.add(PoseFactor(aid_a, aid_b, meas, edge['sigmas']))
                agent_edges_count += 1
            elif kind == 'scale' and mode == 'rigid_sim3':
                lr = float(edge['log_ratio']) - float(np.log(sim3.scale(Tb_loc))) + float(np.log(sim3.scale(Ta_loc)))
                solver.add(ScaleFactor(aid_a, aid_b, lr, float(edge['sigma_log'])))
                agent_edges_count += 1

        if mode == 'rigid_sim3':
            gravity_deg = self.cfg.get('gravity_prior_deg')
            if gravity_deg is not None and float(gravity_deg) > 0.0:
                sigma_rad = float(np.radians(float(gravity_deg)))
                for aid in reg_agents:
                    if aid != reference_agent_id:
                        solver.add(GravityFactor(aid, UP, sigma_rad))

        if any(solver.free.values()) and agent_edges_count > 0:
            solver.optimize(max_iterations=max_iterations)

        for aid in reg_agents:
            T_G_Ai = sim3.validate(solver.nodes[aid])
            if mode == 'rigid_se3':
                T_G_Ai = sim3.pose(T_G_Ai)
            for gid in self.agent_nodes[aid]:
                self.nodes[gid]['global_pose'] = sim3.validate(T_G_Ai @ self.nodes[gid]['local_pose'])

        agent_results = {}
        for agent_id in sorted(self.agent_nodes):
            nodes = self.agent_nodes[agent_id]
            if not nodes:
                agent_results[agent_id] = dict(registered=False, reason='agent_has_no_submaps', T_G_Ai=None, scale=None)
            elif agent_id not in solver.nodes:
                agent_results[agent_id] = dict(registered=False, reason='disconnected_from_gauge', T_G_Ai=None, scale=None)
            else:
                T_G_Ai = sim3.validate(solver.nodes[agent_id])
                if mode == 'rigid_se3':
                    T_G_Ai = sim3.pose(T_G_Ai)
                agent_results[agent_id] = dict(
                    registered=True,
                    reason=None,
                    T_G_Ai=T_G_Ai,
                    scale=float(sim3.scale(T_G_Ai)),
                )

        active_keys = sorted(gauge_component)
        active_edges = [e for e in sorted_edges if e['a'] in gauge_component and e['b'] in gauge_component]
        self.last_active_graph = solver
        self.last_active_edges = active_edges
        self.last_gauge_node = gauge_node
        return dict(
            gauge_node=gauge_node,
            registered_nodes=active_keys,
            agent_results=agent_results,
            graph_stats=dict(
                nodes=len(self.nodes),
                active_nodes=len(active_keys),
                edges=len(sorted_edges),
                active_edges=len(active_edges),
                components=len(components),
                agent_transform_mode=mode,
            ),
            residuals=self._edge_residuals(),
        )

    def solve(self, reference_agent_id, dof=5, max_iterations=25, prior_agents=None, agent_transform_mode='submap_sim3'):
        """Solve the connected component rooted at ``reference_agent_id``'s fixed gauge."""
        if dof not in (5, 7):
            raise ValueError(f'unsupported graph DoF: {dof}')
        if agent_transform_mode not in ('submap_sim3', 'rigid_se3', 'rigid_sim3'):
            raise ValueError(f'unsupported agent_transform_mode: {agent_transform_mode!r}')
        if agent_transform_mode != 'submap_sim3':
            return self._solve_rigid_agent_level(
                reference_agent_id, dof=dof, max_iterations=max_iterations, prior_agents=prior_agents, mode=agent_transform_mode
            )
        ref_nodes = self.agent_nodes.get(reference_agent_id) or []
        if not ref_nodes:
            raise ValueError(f'no valid global gauge for reference agent {reference_agent_id!r}')
        gauge_node = ref_nodes[0]
        self.initialize_from_constraints(reference_agent_id, prior_agents=prior_agents, dof=dof)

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
        self.last_active_graph = active_graph
        self.last_active_edges = active_edges
        self.last_gauge_node = gauge_node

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
