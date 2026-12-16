"""Centralized online ROS 2 multi-agent coordinator and pure-Python state machine."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import threading

import numpy as np

from accord.mapper import sim3
from accord.mapper.matching import verify_pair
from accord.multi_agent.global_graph import GlobalGraph, global_id
from accord.multi_agent.pcm import select_consistent_set

from .protocol import (
    decode_submap_summary,
    encode_agent_correction,
)


class MultiAgentCoordinator:
    """Incremental multi-agent VPR, geometric verification, PCM, and global Sim(3) solver."""

    def __init__(self, session_id, reference_agent_id='', cfg=None, matcher=None, dof=5):
        self.session_id = session_id
        self.reference_agent_id = reference_agent_id
        self.cfg = dict(cfg or {})
        self.matcher = matcher
        self.dof = int(dof)

        self.summaries = {}          # agent_id -> {submap_id -> summary}
        self.local_poses = {}        # agent_id -> {submap_id -> 4x4}
        self._checked_pairs = set()
        self._verified = []          # list of (cand_dict, verify_result)
        self.accepted_constraints = []
        self.rejected_constraints = []
        self.version = 0
        self.corrections = {}
        self.last_graph_stats = {'nodes': 0, 'active_nodes': 0, 'edges': 0, 'active_edges': 0, 'components': 0}

    def _get_matcher(self):
        if self.matcher is None:
            from accord.mapper.features import Features
            self.matcher = Features(self.cfg)
        return self.matcher

    def _retrieve_for_new_summary(self, summary):
        aid, sid = summary['agent_id'], summary['submap_id']
        g_new = np.asarray(summary['global_descriptor'], dtype=np.float32)
        top_k = max(1, int(self.cfg.get('vpr_top_k', 5)))
        min_sim = float(self.cfg.get('vpr_min_similarity', 0.25))

        candidates = []
        for other_aid in sorted(self.summaries):
            if other_aid == aid:
                continue
            scored = []
            for other_sid, other in self.summaries[other_aid].items():
                g_other = np.asarray(other['global_descriptor'], dtype=np.float32)
                if g_new.shape != g_other.shape:
                    continue
                sim = float(g_new @ g_other)
                if sim >= min_sim:
                    scored.append((sim, other_sid))
            scored.sort(key=lambda item: (-item[0], item[1]))
            for sim, other_sid in scored[:top_k]:
                key_a, key_b = sorted(((aid, sid), (other_aid, other_sid)))
                pair_id = (global_id(*key_a), global_id(*key_b))
                if pair_id in self._checked_pairs:
                    continue
                self._checked_pairs.add(pair_id)
                candidates.append({
                    'agent_a': key_a[0],
                    'submap_a': key_a[1],
                    'agent_b': key_b[0],
                    'submap_b': key_b[1],
                    'similarity': sim,
                })
        return candidates

    def _solve(self):
        if not self.reference_agent_id:
            self.reference_agent_id = sorted(self.summaries)[0]
        if not self.summaries.get(self.reference_agent_id):
            return False

        pcm_inputs = [
            {
                'agent_a': cand['agent_a'],
                'submap_a': cand['submap_a'],
                'agent_b': cand['agent_b'],
                'submap_b': cand['submap_b'],
                'T_a_b': res['T_a_b'],
                'scale': res['scale'],
                'confidence': res['confidence'],
            }
            for cand, res in self._verified
        ]

        accepted_idx = []
        rejected_map = {}
        if pcm_inputs:
            paths_by_agent = {}
            for aid, pose_map in self.local_poses.items():
                cum = 0.0
                prev_t = None
                agent_paths = {}
                for sid in sorted(pose_map):
                    t_vec = np.asarray(pose_map[sid], float)[:3, 3]
                    if prev_t is not None:
                        cum += float(np.linalg.norm(t_vec - prev_t))
                    prev_t = t_vec
                    agent_paths[sid] = cum
                paths_by_agent[aid] = agent_paths
            accepted_idx, rejected_map = select_consistent_set(
                pcm_inputs,
                self.local_poses,
                min_clique_size=int(self.cfg.get('pcm_min_consistent_loops', 2)),
                max_translation_m=float(self.cfg.get('pcm_max_translation_m', 0.5)),
                max_rotation_deg=float(self.cfg.get('pcm_max_rotation_deg', 15.0)),
                max_log_scale=float(self.cfg.get('pcm_max_log_scale', 0.20)),
                paths_by_agent=paths_by_agent,
                drift_m_per_m=float(self.cfg.get('pcm_drift_m_per_m', 0.025)),
                drift_deg_per_m=float(self.cfg.get('pcm_drift_deg_per_m', 0.08)),
            )

        graph = GlobalGraph(cfg=self.cfg)
        for aid in sorted(self.summaries):
            submaps_dict = {
                sid: {
                    'timestamp': s['timestamp_ns'] * 1e-9,
                    'T_odom_submap': s['T_odom_submap'].tolist(),
                    'T_map_submap': s['T_map_submap'].tolist(),
                }
                for sid, s in sorted(self.summaries[aid].items())
            }
            graph.add_agent_run(aid, {'submaps': submaps_dict})

        accepted_set = set(accepted_idx)
        new_accepted = []
        new_rejected = []
        for idx, (cand, res) in enumerate(self._verified):
            T_a_b = res['T_a_b']
            scale = float(res['scale'])
            M = np.eye(4)
            M[:3, :3] = (1.0 / scale) * T_a_b[:3, :3]
            M[:3, 3] = T_a_b[:3, 3]
            rec = {
                'source': global_id(cand['agent_a'], cand['submap_a']),
                'target': global_id(cand['agent_b'], cand['submap_b']),
                'T_source_target': M,
                'scale': scale,
                'inliers': res['inliers'],
                'inlier_ratio': res['inlier_ratio'],
                'confidence': res['confidence'],
                'points_a': res['points_a'],
                'points_b': res['points_b'],
            }
            if idx in accepted_set:
                new_accepted.append(rec)
                graph.add_inter_agent_constraint(rec)
            else:
                new_rejected.append({
                    'source': rec['source'],
                    'target': rec['target'],
                    'reason': rejected_map.get(idx, 'pcm_inconsistent'),
                })

        solve_res = graph.solve(self.reference_agent_id, dof=self.dof, prior_agents={self.reference_agent_id})
        self.accepted_constraints = new_accepted
        self.rejected_constraints = new_rejected
        self.last_graph_stats = solve_res['graph_stats']

        next_version = self.version + 1
        new_corrections = {}
        changed = len(solve_res['agent_results']) != len(self.corrections)
        for aid, info in sorted(solve_res['agent_results'].items()):
            prev = self.corrections.get(aid)
            if prev is None or prev['registered'] != info['registered'] or prev['reason'] != info['reason']:
                changed = True
            elif info['registered'] and prev['T_G_Ai'] is not None:
                if not np.allclose(prev['T_G_Ai'], info['T_G_Ai'], atol=1e-6):
                    changed = True
            new_corrections[aid] = {
                'session_id': self.session_id,
                'agent_id': aid,
                'version': next_version if changed else (prev['version'] if prev else next_version),
                'registered': info['registered'],
                'T_G_Ai': info['T_G_Ai'],
                'scale': info['scale'],
                'reason': info['reason'],
            }

        if changed:
            self.version = next_version
            for item in new_corrections.values():
                item['version'] = self.version
            self.corrections = new_corrections
        return changed

    def ingest_summary(self, summary):
        """Ingest one validated submap summary; idempotent on duplicate ``(agent_id, submap_id)``."""
        if summary.get('session_id') and summary['session_id'] != self.session_id:
            raise ValueError(f"summary session_id {summary['session_id']!r} != coordinator {self.session_id!r}")
        aid, sid = summary['agent_id'], summary['submap_id']
        agent_map = self.summaries.setdefault(aid, {})
        if sid in agent_map:
            return {'updated': False, 'version': self.version, 'corrections': self.get_corrections(), 'status': self.status_report()}

        agent_map[sid] = summary
        self.local_poses.setdefault(aid, {})[sid] = np.asarray(summary['T_map_submap'], float)

        candidates = self._retrieve_for_new_summary(summary)
        if candidates:
            matcher = self._get_matcher()
            for cand in candidates:
                feat_a = self.summaries[cand['agent_a']][cand['submap_a']]
                feat_b = self.summaries[cand['agent_b']][cand['submap_b']]
                res = verify_pair(
                    feat_a,
                    feat_b,
                    matcher,
                    self.cfg,
                    depth_tolerance=float(self.cfg.get('loop_depth_relative_error', 0.2)),
                    bidirectional=bool(self.cfg.get('inter_agent_bidirectional', True)),
                )
                if res['accepted']:
                    self._verified.append((cand, res))
                else:
                    self.rejected_constraints.append({
                        'source': global_id(cand['agent_a'], cand['submap_a']),
                        'target': global_id(cand['agent_b'], cand['submap_b']),
                        'reason': res['reason'],
                    })

        updated = self._solve()
        return {
            'updated': updated,
            'version': self.version,
            'corrections': self.get_corrections(),
            'status': self.status_report(),
        }

    def get_corrections(self):
        return {aid: dict(item) for aid, item in self.corrections.items()}

    def status_report(self):
        registered = sum(1 for c in self.corrections.values() if c['registered'])
        return {
            'session_id': self.session_id,
            'reference_agent_id': self.reference_agent_id,
            'version': self.version,
            'agents': len(self.summaries),
            'registered_agents': registered,
            'unregistered_agents': len(self.summaries) - registered,
            'submaps': sum(len(v) for v in self.summaries.values()),
            'accepted_constraints': len(self.accepted_constraints),
            'rejected_constraints': len(self.rejected_constraints),
            'graph': dict(self.last_graph_stats),
        }


def main(args=None):
    import os
    from geometry_msgs.msg import TransformStamped
    import rclpy
    from rclpy.node import Node
    from scipy.spatial.transform import Rotation
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster
    import yaml

    class CoordinatorNode(Node):
        def __init__(self):
            super().__init__('accord_coordinator')
            self.declare_parameter('accord_root', os.environ.get('ACCORD_ROOT', str(Path.cwd())))
            root = Path(self.get_parameter('accord_root').value).expanduser().resolve()
            if str(root / 'src') not in sys.path:
                sys.path.insert(0, str(root / 'src'))

            self.declare_parameter('config', 'config/accord.yaml')
            self.declare_parameter('session_id', 'live_session')
            self.declare_parameter('reference_agent_id', '')
            self.declare_parameter('global_frame', 'global_map')
            self.declare_parameter('summary_topic', '/accord/submap_summary')
            self.declare_parameter('correction_topic', '/accord/agent_correction')
            self.declare_parameter('dof', 5)
            self.declare_parameter('solve_period_s', 1.0)

            cfg_path = Path(self.get_parameter('config').value)
            if not cfg_path.is_absolute():
                cfg_path = (root / cfg_path).resolve()
            cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8')).get('mapping', {})

            self.global_frame = str(self.get_parameter('global_frame').value)
            self.coordinator = MultiAgentCoordinator(
                session_id=str(self.get_parameter('session_id').value),
                reference_agent_id=str(self.get_parameter('reference_agent_id').value),
                cfg=cfg,
                dof=int(self.get_parameter('dof').value),
            )
            self._queue = deque()
            self._lock = threading.Lock()
            self.correction_pub = self.create_publisher(String, str(self.get_parameter('correction_topic').value), 10)
            self.tf_broadcaster = TransformBroadcaster(self)
            self.summary_sub = self.create_subscription(
                String,
                str(self.get_parameter('summary_topic').value),
                self.on_summary,
                50,
            )
            period = float(self.get_parameter('solve_period_s').value)
            self.timer = self.create_timer(period, self.process_queue)

        def on_summary(self, msg):
            try:
                summary = decode_submap_summary(msg.data)
            except (ValueError, KeyError, TypeError) as exc:
                self.get_logger().warning(f'Rejected invalid SubmapSummary: {exc}')
                return
            with self._lock:
                self._queue.append(summary)

        def process_queue(self):
            batch = []
            with self._lock:
                while self._queue:
                    batch.append(self._queue.popleft())
            updated = False
            for item in batch:
                res = self.coordinator.ingest_summary(item)
                updated = updated or res['updated']

            corrections = self.coordinator.get_corrections()
            if updated:
                for corr in corrections.values():
                    out = String()
                    out.data = encode_agent_correction(**corr)
                    self.correction_pub.publish(out)

            stamp = self.get_clock().now().to_msg()
            transforms = []
            for aid, corr in corrections.items():
                if not corr['registered'] or corr['T_G_Ai'] is None:
                    continue
                T_pose = sim3.pose(corr['T_G_Ai'])
                tf = TransformStamped()
                tf.header.stamp = stamp
                tf.header.frame_id = self.global_frame
                tf.child_frame_id = f'{aid}/map'
                tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = T_pose[:3, 3]
                q = Rotation.from_matrix(T_pose[:3, :3]).as_quat()
                tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
                transforms.append(tf)
            if transforms:
                self.tf_broadcaster.sendTransform(transforms)

    rclpy.init(args=args)
    node = None
    try:
        node = CoordinatorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
