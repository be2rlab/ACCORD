#!/usr/bin/env python3
"""Reproducible multi-agent mapping ablation and benchmark runner."""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from accord.multi_agent.fusion import QualityGateError, RevisitCache, fuse_session, load_agent_run
from accord.multi_agent.registration import VerifyCache
from accord.multi_agent.session import load_session
import score_session as scorer

ALLOWED_TOP_KEYS = {'defaults', 'variants', 'cases', 'comparisons'}
ALLOWED_DEFAULT_KEYS = {'matcher', 'seeds', 'voxel_m', 'pixel_step', 'cfg', 'reference_voxel_m'}
ALLOWED_VARIANT_KEYS = {
    'id', 'kind', 'inherits', 'mode', 'dof', 'revisit', 'voxel_m', 'pixel_step', 'cfg', 'description'
}
ALLOWED_CASE_KEYS = {
    'case_id', 'session', 'data_root', 'reference_manifest', 'capture_type',
    'device_ids', 'recording_ids', 'duration_s', 'overlap_s', 'split',
    'expected_agents', 'negative', 'matcher', 'seeds', 'notes',
}

DEFAULT_COMPARISONS = [
    ('A2', 'A1'),
    ('A3', 'A2'),
    ('D2', 'D1'),
    ('D2', 'D3'),
    ('U', 'A3'),
    ('J', 'D2'),
    ('J', 'J0'),
    ('UJ', 'U'),
]

SUMMARY_FIELDS = [
    'case_id', 'split', 'capture_type', 'negative', 'variant', 'seed',
    'status', 'fallback_reason', 'quality_gate_passed',
    'expected_agents', 'connected_agents', 'correctly_registered_agents',
    'full_reg_success', 'false_merge',
    'solo_ate_mean_m', 'joint_ate_rmse_m', 'joint_ate_agent_mean_m',
    'cross_ate_nonref_rmse_m', 'cross_ate_nonref_agent_mean_m',
    'chamfer_mean_m', 'acc_mean_m', 'comp_mean_m',
    'f1_05', 'f1_10', 'f1_20', 'f1_50',
    'dropped_point_ratio', 'coverage_20cm',
    'accepted_constraints', 'rejected_constraints',
    'loop_precision', 'loop_recall_cand', 'loop_denom_scope',
    'intra_revisit_pairs', 'inter_revisit_pairs',
    'total_s', 'peak_ram_mb', 'peak_vram_mb',
    'cache_state', 'evidence_relpath',
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(raw: str | Path | None, base_dir: Path) -> Path | None:
    if raw is None:
        return None
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    rel = (base_dir / p).resolve()
    if rel.exists():
        return rel
    return (ROOT / p).resolve()


def _code_signature() -> dict:
    try:
        git_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        git_sha = 'unknown'
    files = sorted(
        list((ROOT / 'src/accord/multi_agent').glob('*.py'))
        + [
            ROOT / 'src/accord/mapper/matching.py',
            ROOT / 'src/accord/mapper/graph.py',
            ROOT / 'src/accord/mapper/revisit.py',
            ROOT / 'src/accord/mapper/fusion.py',
            ROOT / 'src/accord/mapper/sim3.py',
            ROOT / 'scripts/fuse_session.py',
            ROOT / 'scripts/score_session.py',
            ROOT / 'scripts/benchmark_multi_agent.py',
        ]
    )
    file_hashes = {
        p.relative_to(ROOT).as_posix(): _sha256_file(p)
        for p in files if p.is_file()
    }
    return {'git_sha': git_sha, 'files': file_hashes}


def _model_signature(matcher_name: str) -> dict:
    if matcher_name == 'dots':
        return {'matcher': 'dots', 'weights': {}}
    if matcher_name == 'xfeat':
        weights = {}
        for rel in (
            'thirdparty/accelerated_features/weights/xfeat.pt',
            'thirdparty/accelerated_features/weights/xfeat-lighterglue.pt',
        ):
            p = ROOT / rel
            weights[rel] = _sha256_file(p) if p.is_file() else None
        return {'matcher': 'xfeat', 'weights': weights}
    raise ValueError(f'unsupported matcher: {matcher_name!r}')


def _validate_keys(mapping: dict, allowed: set[str], label: str) -> None:
    unknown = set(mapping.keys()) - allowed
    if unknown:
        raise ValueError(f'Unknown keys in {label}: {sorted(unknown)}')


def _deep_merge_variant(base: dict, override: dict) -> dict:
    merged = dict(base)
    base_cfg = dict(base.get('cfg') or {})
    over_cfg = dict(override.get('cfg') or {})
    for k, v in override.items():
        if k in ('cfg', 'inherits'):
            continue
        merged[k] = v
    merged['cfg'] = {**base_cfg, **over_cfg}
    return merged


def resolve_variants(raw_variants: list[dict], defaults: dict) -> list[dict]:
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for item in raw_variants:
        if not isinstance(item, dict):
            raise ValueError('Each variant entry must be a mapping')
        _validate_keys(item, ALLOWED_VARIANT_KEYS, f"variant {item.get('id', '?')}")
        vid = str(item.get('id') or '').strip()
        if not vid:
            raise ValueError('Every variant must specify a non-empty id')
        if vid in by_id:
            raise ValueError(f'Duplicate variant id: {vid!r}')
        by_id[vid] = item
        order.append(vid)

    resolved: dict[str, dict] = {}

    def _resolve_one(vid: str, stack: set[str]) -> dict:
        if vid in resolved:
            return resolved[vid]
        if vid in stack:
            raise ValueError(f'Cyclic variant inheritance involving {vid!r}')
        raw = by_id[vid]
        parent_id = raw.get('inherits')
        if parent_id is not None:
            if parent_id not in by_id:
                raise ValueError(f'Variant {vid!r} inherits unknown parent {parent_id!r}')
            parent = _resolve_one(parent_id, stack | {vid})
        else:
            parent = {
                'kind': 'fusion',
                'mode': 'auto',
                'dof': 7,
                'revisit': False,
                'voxel_m': defaults.get('voxel_m'),
                'pixel_step': defaults.get('pixel_step'),
                'cfg': dict(defaults.get('cfg') or {}),
                'description': '',
            }
        merged = _deep_merge_variant(parent, raw)
        merged['id'] = vid
        if merged.get('kind') == 'solo':
            merged.setdefault('description', '')
        else:
            merged['kind'] = 'fusion'
            cfg = dict(merged.get('cfg') or {})
            cfg.setdefault('pcm_mode', 'drift')
            if cfg.get('pcm_mode') is False:
                cfg['pcm_mode'] = 'off'
            cfg.setdefault('agent_transform_mode', 'submap_sim3')
            cfg.setdefault('enable_pose_guided_stage2', True)
            cfg.setdefault('enable_post_solve_pruning', True)
            cfg.setdefault('revisit_scope', 'all')
            cfg.setdefault('fuse_weighted', True)
            cfg.setdefault('gravity_prior_deg', 2.0)
            cfg.setdefault('joint_refinement', False)
            cfg.setdefault('joint_lock_poses', False)
            merged['cfg'] = cfg
        resolved[vid] = merged
        return merged

    return [_resolve_one(vid, set()) for vid in order]


def load_benchmark_config(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing benchmark config: {config_path}')
    raw = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('Benchmark config must be a YAML mapping')
    _validate_keys(raw, ALLOWED_TOP_KEYS, 'benchmark config')

    defaults = raw.get('defaults') or {}
    if not isinstance(defaults, dict):
        raise ValueError('defaults must be a mapping')
    _validate_keys(defaults, ALLOWED_DEFAULT_KEYS, 'defaults')
    defaults = {
        'matcher': str(defaults.get('matcher', 'xfeat')),
        'seeds': [int(s) for s in (defaults.get('seeds') or [0])],
        'voxel_m': defaults.get('voxel_m'),
        'pixel_step': defaults.get('pixel_step'),
        'reference_voxel_m': defaults.get('reference_voxel_m'),
        'cfg': dict(defaults.get('cfg') or {}),
    }

    raw_variants = raw.get('variants')
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError('variants must be a non-empty list')
    variants = resolve_variants(raw_variants, defaults)

    raw_cases = raw.get('cases')
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError('cases must be a non-empty list')
    cases = []
    seen_cases = set()
    base_dir = config_path.parent
    for entry in raw_cases:
        if not isinstance(entry, dict):
            raise ValueError('Each case entry must be a mapping')
        _validate_keys(entry, ALLOWED_CASE_KEYS, f"case {entry.get('case_id', '?')}")
        cid = str(entry.get('case_id') or '').strip()
        if not cid:
            raise ValueError('Every case must specify case_id')
        if cid in seen_cases:
            raise ValueError(f'Duplicate case_id: {cid!r}')
        seen_cases.add(cid)
        for req in ('session', 'data_root', 'capture_type', 'split', 'expected_agents', 'negative'):
            if req not in entry:
                raise ValueError(f'Case {cid!r} missing required field {req!r}')
        cases.append({
            'case_id': cid,
            'session': _resolve_path(entry['session'], base_dir),
            'data_root': _resolve_path(entry['data_root'], base_dir),
            'reference_manifest': _resolve_path(entry.get('reference_manifest'), base_dir),
            'capture_type': str(entry['capture_type']),
            'device_ids': list(entry.get('device_ids') or ['unknown']),
            'recording_ids': list(entry.get('recording_ids') or ['unknown']),
            'duration_s': entry.get('duration_s', 'unknown'),
            'overlap_s': entry.get('overlap_s', 'unknown'),
            'split': str(entry['split']),
            'expected_agents': [str(a) for a in entry['expected_agents']],
            'negative': bool(entry['negative']),
            'matcher': str(entry.get('matcher') or defaults['matcher']),
            'seeds': [int(s) for s in (entry.get('seeds') or defaults['seeds'])],
            'notes': entry.get('notes', ''),
        })

    comparisons = raw.get('comparisons') or list(DEFAULT_COMPARISONS)
    return {
        'config_path': str(config_path),
        'config_sha256': _sha256_file(config_path),
        'defaults': defaults,
        'variants': variants,
        'cases': cases,
        'comparisons': [tuple(c) for c in comparisons],
    }


def _check_case_inputs(case: dict) -> tuple[list[str], dict]:
    missing = []
    hashes = {}
    sess_path = case['session']
    if sess_path is None or not sess_path.is_file():
        missing.append(f'session missing: {sess_path}')
        return missing, hashes
    hashes['session_yaml'] = _sha256_file(sess_path)
    try:
        spec = load_session(sess_path, allow_legacy=True)
    except Exception as exc:
        missing.append(f'session invalid ({sess_path}): {exc}')
        return missing, hashes

    hashes['agents'] = {}
    for ag in spec.agents:
        ag_h = {}
        for rel in ('manifest.json', 'run.json', 'map/map_index.json', 'map/graph.json'):
            fp = ag.artifact / rel
            if fp.is_file():
                ag_h[rel] = _sha256_file(fp)
        hashes['agents'][ag.agent_id] = ag_h

    data_root = case['data_root']
    if data_root is None or not data_root.is_dir():
        missing.append(f'data_root missing: {data_root}')

    ref_man = case['reference_manifest']
    if ref_man is not None:
        if not ref_man.is_file():
            missing.append(f'reference_manifest missing: {ref_man}')
        else:
            hashes['reference_manifest'] = _sha256_file(ref_man)
    return missing, hashes


class _DotsMatcher:
    def extract(self, rgb):
        rows, cols = np.nonzero(rgb[:, :, 2])
        if not len(rows):
            return np.zeros((0, 2), np.float32), None
        names = rgb[rows, cols, 0].astype(np.float32) * 256 + rgb[rows, cols, 1]
        return np.column_stack((cols, rows)).astype(np.float32), names[:, None]

    def match(self, a, b):
        if a['descriptors'] is None or b['descriptors'] is None:
            return np.empty((0, 2), int)
        _, ia, ib = np.intersect1d(a['descriptors'][:, 0], b['descriptors'][:, 0], return_indices=True)
        return np.column_stack((ia, ib))


class _CachingMatcher:
    """Per-case deterministic match cache that preserves exact matcher outputs and counts hits/misses."""

    def __init__(self, base):
        self._base = base
        self._cache: dict[bytes, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    def reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0

    def extract(self, rgb):
        return self._base.extract(rgb)

    @staticmethod
    def _kit_digest(kit: dict) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        shape = tuple(int(x) for x in kit['shape'])
        h.update(repr(shape).encode('ascii'))
        h.update(np.ascontiguousarray(kit['pixels'], dtype=np.float32).tobytes())
        desc = kit.get('descriptors')
        if desc is not None:
            h.update(b'\x01')
            h.update(np.ascontiguousarray(desc, dtype=np.float32).tobytes())
        else:
            h.update(b'\x00')
        return h.digest()

    def match(self, a, b):
        key = self._kit_digest(a) + self._kit_digest(b)
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached.copy()
        res = np.asarray(self._base.match(a, b), dtype=int)
        self._cache[key] = res.copy()
        self.misses += 1
        return res


def _get_matcher(name: str, cache: dict, cfg: dict):
    if name in cache:
        return cache[name]
    if name == 'dots':
        cache[name] = _DotsMatcher()
    elif name == 'xfeat':
        from accord.mapper.features import Features
        cache[name] = Features({
            'xfeat_path': cfg.get('xfeat_path', 'thirdparty/accelerated_features'),
            'xfeat_features': int(cfg.get('xfeat_features', 2048)),
        })
    else:
        raise ValueError(f'unsupported matcher: {name!r}')
    return cache[name]


def _peak_memory_mb() -> tuple[float, float | None]:
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vram_mb = None
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        if torch.cuda.is_available():
            vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    return float(rss_mb), vram_mb


def _reset_vram_peak() -> None:
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _compute_run_signature(code_sig: dict, model_sig: dict, input_hashes: dict, variant: dict, seed: int, case: dict) -> str:
    payload = {
        'code': code_sig,
        'model': model_sig,
        'inputs': input_hashes,
        'variant': variant,
        'seed': int(seed),
        'case_eval': {
            'expected_agents': case['expected_agents'],
            'negative': case['negative'],
            'data_root': str(case['data_root']),
            'reference_manifest': str(case['reference_manifest']) if case['reference_manifest'] else None,
        },
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def _extract_summary_row(case: dict, variant: dict, seed: int, status_rec: dict, eval_rec: dict | None, report_rec: dict | None, timings: dict | None, run_dir: Path, out_root: Path) -> dict:
    vid = variant['id']
    reg = (eval_rec or {}).get('registration') or {}
    jma = (eval_rec or {}).get('joint_multi_agent_ate') or {}
    jma_ov = jma.get('overall') or {}
    jma_am = jma.get('agent_mean') or {}
    ca = (eval_rec or {}).get('cross_agent_alignment') or {}
    ca_nr_pool = ca.get('non_reference_pooled') or {}
    ca_nr_mean = ca.get('non_reference_agent_mean') or {}
    surf = (eval_rec or {}).get('surface') or {}
    th = surf.get('thresholds') or {}
    cs = (report_rec or {}).get('constraints_summary') or {}
    le = (eval_rec or {}).get('loop_evaluation') or {}
    rv = (report_rec or {}).get('revisit_stats') or {}

    solo_vals = [
        v['position_m']
        for v in ((eval_rec or {}).get('single_agent_local_ate') or {}).values()
        if isinstance(v, dict) and v.get('position_m') is not None
    ]
    solo_mean = float(np.mean(solo_vals)) if solo_vals else (eval_rec or {}).get('solo_ate_mean_m')

    # Solo surface fallback summary if variant S.
    if vid == 'S' and not surf and (eval_rec or {}).get('per_agent_surface'):
        ps = list(eval_rec['per_agent_surface'].values())
        chamfer = float(np.mean([x['chamfer_mean_m'] for x in ps])) if ps else None
        acc = float(np.mean([x['accuracy_mean_m'] for x in ps])) if ps else None
        comp = float(np.mean([x['completeness_mean_m'] for x in ps])) if ps else None
        cov = float(np.mean([x['coverage_20cm'] for x in ps])) if ps else None
        f1_05 = float(np.mean([x['thresholds']['0.05']['f1'] for x in ps])) if ps else None
        f1_10 = float(np.mean([x['thresholds']['0.10']['f1'] for x in ps])) if ps else None
        f1_20 = float(np.mean([x['thresholds']['0.20']['f1'] for x in ps])) if ps else None
        f1_50 = float(np.mean([x['thresholds']['0.50']['f1'] for x in ps])) if ps else None
        dropped = float(np.mean([x['dropped_point_ratio'] for x in ps])) if ps else None
    else:
        chamfer = surf.get('chamfer_mean_m')
        acc = surf.get('accuracy_mean_m')
        comp = surf.get('completeness_mean_m')
        cov = surf.get('coverage_20cm')
        f1_05 = (th.get('0.05') or {}).get('f1')
        f1_10 = (th.get('0.10') or {}).get('f1')
        f1_20 = (th.get('0.20') or {}).get('f1')
        f1_50 = (th.get('0.50') or {}).get('f1')
        dropped = surf.get('dropped_point_ratio')

    return {
        'case_id': case['case_id'],
        'split': case['split'],
        'capture_type': case['capture_type'],
        'negative': case['negative'],
        'variant': vid,
        'seed': int(seed),
        'status': status_rec.get('status'),
        'fallback_reason': status_rec.get('fallback_reason'),
        'quality_gate_passed': (report_rec or {}).get('passed'),
        'expected_agents': len(case['expected_agents']),
        'connected_agents': reg.get('connected_agent_count') if reg else (1 if vid == 'S' else None),
        'correctly_registered_agents': reg.get('correctly_registered_count'),
        'full_reg_success': reg.get('full_registration_success'),
        'false_merge': reg.get('false_merge_session'),
        'solo_ate_mean_m': solo_mean,
        'joint_ate_rmse_m': jma_ov.get('rmse_m'),
        'joint_ate_agent_mean_m': jma_am.get('rmse_m'),
        'cross_ate_nonref_rmse_m': ca_nr_pool.get('rmse_m'),
        'cross_ate_nonref_agent_mean_m': ca_nr_mean.get('rmse_m'),
        'chamfer_mean_m': chamfer,
        'acc_mean_m': acc,
        'comp_mean_m': comp,
        'f1_05': f1_05,
        'f1_10': f1_10,
        'f1_20': f1_20,
        'f1_50': f1_50,
        'dropped_point_ratio': dropped,
        'coverage_20cm': cov,
        'accepted_constraints': cs.get('accepted'),
        'rejected_constraints': cs.get('rejected'),
        'loop_precision': le.get('precision'),
        'loop_recall_cand': le.get('recall_on_verified_candidates'),
        'loop_denom_scope': le.get('denominator_scope'),
        'intra_revisit_pairs': rv.get('intra_agent_pairs'),
        'inter_revisit_pairs': rv.get('inter_agent_pairs'),
        'total_s': (timings or {}).get('total_s'),
        'peak_ram_mb': (timings or {}).get('peak_ram_mb'),
        'peak_vram_mb': (timings or {}).get('peak_vram_mb'),
        'cache_state': (timings or {}).get('cache_state'),
        'evidence_relpath': run_dir.relative_to(out_root).as_posix(),
    }


def _build_comparisons(rows: list[dict], comparisons: list[tuple[str, str]]) -> list[dict]:
    by_key = {(r['case_id'], r['variant'], int(r['seed'])): r for r in rows}
    cases_seeds = sorted({(r['case_id'], int(r['seed'])) for r in rows})
    metric_specs = [
        ('joint_ate_rmse_m', 'lower'),
        ('joint_ate_agent_mean_m', 'lower'),
        ('cross_ate_nonref_rmse_m', 'lower'),
        ('cross_ate_nonref_agent_mean_m', 'lower'),
        ('chamfer_mean_m', 'lower'),
        ('acc_mean_m', 'lower'),
        ('comp_mean_m', 'lower'),
        ('f1_20', 'higher'),
        ('coverage_20cm', 'higher'),
        ('correctly_registered_agents', 'higher'),
        ('loop_precision', 'higher'),
        ('loop_recall_cand', 'higher'),
        ('total_s', 'lower'),
    ]
    out_rows = []
    for var_a, var_b in comparisons:
        for cid, seed in cases_seeds:
            ra = by_key.get((cid, var_a, seed))
            rb = by_key.get((cid, var_b, seed))
            if ra is None or rb is None:
                continue
            same_reg = (ra.get('connected_agents') == rb.get('connected_agents'))
            full_reg_a = bool(ra.get('full_reg_success'))
            full_reg_b = bool(rb.get('full_reg_success'))
            both_full_reg = full_reg_a and full_reg_b
            for m_name, better in metric_specs:
                va = ra.get(m_name)
                vb = rb.get(m_name)
                delta = (float(va) - float(vb)) if (va is not None and vb is not None) else None
                improved = None
                if delta is not None:
                    improved = (delta < 0.0) if better == 'lower' else (delta > 0.0)
                out_rows.append({
                    'comparison': f'{var_a}-{var_b}',
                    'case_id': cid,
                    'seed': seed,
                    'metric': m_name,
                    'better_direction': better,
                    'val_a': va,
                    'val_b': vb,
                    'delta_a_minus_b': delta,
                    'improved': improved,
                    'same_connected_count': same_reg,
                    'both_full_reg': both_full_reg,
                    'full_reg_a': full_reg_a,
                    'full_reg_b': full_reg_b,
                    'false_merge_a': ra.get('false_merge'),
                    'false_merge_b': rb.get('false_merge'),
                    'connected_a': ra.get('connected_agents'),
                    'connected_b': rb.get('connected_agents'),
                    'status_a': ra.get('status'),
                    'status_b': rb.get('status'),
                })
    return out_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _fmt(v, fmt='.3f'):
    if v is None or v == '':
        return 'N/A'
    return f'{float(v):{fmt}}'


def _write_report_md(path: Path, cfg: dict, summary_rows: list[dict], comp_rows: list[dict]) -> None:
    lines = [
        '# Multi-Agent Benchmark Report',
        '',
        f"- Config: `{cfg['config_path']}` (sha256 `{cfg['config_sha256'][:12]}`)",
        f'- Total runs recorded: `{len(summary_rows)}`',
        '',
        '## Summary Table',
        '',
        '| Case | Split | Variant | Seed | Status | Reg | Joint ATE (m) | Cross ATE (m) | Chamfer (m) | F1@20cm | Cov@20cm | Acc/Rej | Time (s) | Evidence |',
        '|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in summary_rows:
        reg_str = f"{r['correctly_registered_agents'] or 0}/{r['expected_agents']}"
        acc_rej = f"{r['accepted_constraints']}/{r['rejected_constraints']}" if r['accepted_constraints'] is not None else 'N/A'
        ev = f"[dir]({r['evidence_relpath']})"
        lines.append(
            f"| {r['case_id']} | {r['split']} | {r['variant']} | {r['seed']} | {r['status']} | {reg_str} | "
            f"{_fmt(r['joint_ate_rmse_m'])} | {_fmt(r['cross_ate_nonref_rmse_m'])} | "
            f"{_fmt(r['chamfer_mean_m'])} | {_fmt(r['f1_20'])} | {_fmt(r['coverage_20cm'])} | "
            f"{acc_rej} | {_fmt(r['total_s'], '.2f')} | {ev} |"
        )
    lines.extend([
        '',
        '## Paired Comparisons (A - B)',
        '',
        '| Pair | Case | Seed | Metric | Better | Val A | Val B | Delta (A-B) | Improved | Same Reg |',
        '|---|---|---:|---|---|---|---|---:|---|---|',
    ])
    for c in comp_rows:
        lines.append(
            f"| {c['comparison']} | {c['case_id']} | {c['seed']} | {c['metric']} | {c['better_direction']} | "
            f"{_fmt(c['val_a'])} | {_fmt(c['val_b'])} | {_fmt(c['delta_a_minus_b'], '+.4f')} | "
            f"{c['improved']} | {c['same_connected_count']} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True, help='Path to benchmark YAML config')
    p.add_argument('--out', type=Path, required=True, help='Output directory for benchmark runs')
    p.add_argument('--dry-run', action='store_true', help='Validate config, print matrix, and list missing inputs')
    p.add_argument('--resume', action='store_true', help='Reuse completed runs with identical run_signature; refuse mismatched signatures')
    p.add_argument('--cases', type=str, default=None, help='Comma-separated case_ids to run')
    p.add_argument('--variants', type=str, default=None, help='Comma-separated variant ids to run')
    p.add_argument('--seeds', type=str, default=None, help='Comma-separated seed integers to run')
    p.add_argument('--no-shared-descriptor-cache', action='store_true', help='Disable shared descriptor cache across variants')
    p.add_argument('--no-match-cache', action='store_true', help='Disable per-case deterministic matcher cache across variants/seeds')
    p.add_argument('--no-preload-cache', action='store_true', help='Disable per-case read-only preloaded submaps cache')
    p.add_argument('--no-verify-cache', action='store_true', help='Disable per-case verify_pair cache')
    p.add_argument('--no-revisit-cache', action='store_true', help='Disable per-case revisit Agreement cache')
    p.add_argument('--no-caches', action='store_true', help='Disable all caches (descriptor, match, preload, verify, revisit)')
    p.add_argument('--reference-voxel-m', type=float, default=None, help='Override reference voxel size in scorer')
    args = p.parse_args(argv)
    no_desc_cache = bool(args.no_shared_descriptor_cache or args.no_caches)
    no_match_cache = bool(args.no_match_cache or args.no_caches)
    no_preload_cache = bool(args.no_preload_cache or args.no_caches)
    no_verify_cache = bool(args.no_verify_cache or args.no_caches)
    no_revisit_cache = bool(args.no_revisit_cache or args.no_caches)

    cfg = load_benchmark_config(args.config)
    case_filter = {s.strip() for s in args.cases.split(',') if s.strip()} if args.cases else None
    var_filter = {s.strip() for s in args.variants.split(',') if s.strip()} if args.variants else None
    seed_filter = {int(s.strip()) for s in args.seeds.split(',') if s.strip()} if args.seeds else None

    cases = [c for c in cfg['cases'] if case_filter is None or c['case_id'] in case_filter]
    variants = [v for v in cfg['variants'] if var_filter is None or v['id'] in var_filter]
    if not cases:
        raise ValueError('No matching cases selected')
    if not variants:
        raise ValueError('No matching variants selected')

    # Print matrix and check inputs.
    missing_by_case = {}
    hashes_by_case = {}
    for case in cases:
        missing, hashes = _check_case_inputs(case)
        missing_by_case[case['case_id']] = missing
        hashes_by_case[case['case_id']] = hashes

    if args.dry_run:
        print(f"Benchmark config OK: {cfg['config_path']}")
        print(f"Variants ({len(variants)}): {[v['id'] for v in variants]}")
        print(f"Cases ({len(cases)}):")
        for case in cases:
            seeds = [s for s in case['seeds'] if seed_filter is None or s in seed_filter]
            miss = missing_by_case[case['case_id']]
            status = 'READY' if not miss else f'MISSING({len(miss)})'
            print(
                f"  - {case['case_id']} [split={case['split']}, type={case['capture_type']}, "
                f"neg={case['negative']}, matcher={case['matcher']}, seeds={seeds}] -> {status}"
            )
            for m in miss:
                print(f"      * {m}")
        return 0

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    code_sig = _code_signature()
    matcher_cache: dict = {}
    summary_rows = []

    for case in cases:
        cid = case['case_id']
        seeds = [s for s in case['seeds'] if seed_filter is None or s in seed_filter]
        missing = missing_by_case[cid]
        model_sig = _model_signature(case['matcher'])
        desc_cache_dir = None if no_desc_cache else (out_root / '_descriptor_cache' / cid)
        case_match_cache: _CachingMatcher | None = None
        case_preloaded: dict | None = None
        case_verify_cache: VerifyCache | None = None if no_verify_cache else VerifyCache()
        case_revisit_cache: RevisitCache | None = None if no_revisit_cache else RevisitCache()

        for seed in seeds:
            a3_eval_path: Path | None = None
            a3_report_path: Path | None = None
            for variant in variants:
                vid = variant['id']
                run_dir = out_root / cid / vid / str(seed)
                meta_path = run_dir / 'run_metadata.json'
                status_path = run_dir / 'status.json'
                eval_path = run_dir / 'evaluation.json'
                timings_path = run_dir / 'timings.json'
                log_path = run_dir / 'run.log'
                fused_dir = run_dir / 'fused'
                report_json_path = fused_dir / 'report.json'

                run_sig = _compute_run_signature(code_sig, model_sig, hashes_by_case[cid], variant, seed, case)

                if run_dir.exists() and any(run_dir.iterdir()):
                    if not args.resume:
                        raise FileExistsError(f'Output already exists (pass --resume or pick new --out): {run_dir}')
                    if not meta_path.is_file() or not status_path.is_file():
                        raise RuntimeError(f'Cannot resume incomplete directory without metadata/status: {run_dir}')
                    prev_meta = json.loads(meta_path.read_text(encoding='utf-8'))
                    if prev_meta.get('run_signature') != run_sig:
                        raise RuntimeError(
                            f'Refusing to resume {run_dir}: run_signature mismatch '
                            f'(existing={prev_meta.get("run_signature", "")[:12]}, current={run_sig[:12]})'
                        )
                    prev_status = json.loads(status_path.read_text(encoding='utf-8'))
                    if prev_status.get('status') in ('completed', 'fallback', 'failed', 'blocked'):
                        eval_rec = json.loads(eval_path.read_text(encoding='utf-8')) if eval_path.is_file() else None
                        report_rec = json.loads(report_json_path.read_text(encoding='utf-8')) if report_json_path.is_file() else None
                        timings_rec = json.loads(timings_path.read_text(encoding='utf-8')) if timings_path.is_file() else None
                        if vid == 'A3' and prev_status.get('status') == 'completed' and eval_path.is_file():
                            a3_eval_path = eval_path
                            a3_report_path = report_json_path
                        summary_rows.append(_extract_summary_row(case, variant, seed, prev_status, eval_rec, report_rec, timings_rec, run_dir, out_root))
                        continue

                run_dir.mkdir(parents=True, exist_ok=True)
                run_meta = {
                    'case_id': cid,
                    'variant': vid,
                    'seed': int(seed),
                    'run_signature': run_sig,
                    'resolved_variant': variant,
                    'case_metadata': {
                        k: (str(v) if isinstance(v, Path) else v)
                        for k, v in case.items()
                    },
                    'code_signature': code_sig,
                    'model_signature': model_sig,
                    'input_hashes': hashes_by_case[cid],
                }
                meta_path.write_text(json.dumps(run_meta, indent=2) + '\n', encoding='utf-8')

                if missing:
                    resume_cmd = (
                        f"python3 scripts/benchmark_multi_agent.py --config {cfg['config_path']} "
                        f"--out {out_root} --cases {cid} --variants {vid} --seeds {seed} --resume"
                    )
                    status_rec = {
                        'status': 'blocked',
                        'fallback_reason': None,
                        'reason': '; '.join(missing),
                        'resume_command': resume_cmd,
                    }
                    status_path.write_text(json.dumps(status_rec, indent=2) + '\n', encoding='utf-8')
                    timings_path.write_text(json.dumps({'total_s': 0.0, 'peak_ram_mb': _peak_memory_mb()[0], 'peak_vram_mb': None, 'cache_state': 'blocked'}, indent=2) + '\n', encoding='utf-8')
                    log_path.write_text(f"BLOCKED: {status_rec['reason']}\nResume: {resume_cmd}\n", encoding='utf-8')
                    summary_rows.append(_extract_summary_row(case, variant, seed, status_rec, None, None, None, run_dir, out_root))
                    continue

                log_buf = io.StringIO()
                t0_run = time.monotonic()
                _reset_vram_peak()
                eval_rec = None
                report_rec = None
                timings_rec = None
                status_rec = {'status': 'completed', 'fallback_reason': None, 'reason': None}

                with contextlib.redirect_stdout(log_buf), contextlib.redirect_stderr(log_buf):
                    try:
                        ref_vox = args.reference_voxel_m
                        if ref_vox is None:
                            ref_vox = cfg['defaults'].get('reference_voxel_m')
                        if variant.get('kind') == 'solo':
                            eval_rec = scorer.score_solo_session(
                                case['session'],
                                case['data_root'],
                                reference_manifest=case['reference_manifest'],
                                reference_voxel_m=ref_vox,
                            )
                            eval_path.write_text(json.dumps(eval_rec, indent=2, allow_nan=False) + '\n', encoding='utf-8')
                            rss_mb, vram_mb = _peak_memory_mb()
                            timings_rec = {
                                'total_s': float(time.monotonic() - t0_run),
                                'peak_ram_mb': rss_mb,
                                'peak_vram_mb': vram_mb,
                                'cache_state': 'n/a',
                            }
                        else:
                            base_matcher = _get_matcher(case['matcher'], matcher_cache, variant.get('cfg') or {})
                            if no_match_cache:
                                active_matcher = base_matcher
                            else:
                                if case_match_cache is None or getattr(case_match_cache, '_base', None) is not base_matcher:
                                    case_match_cache = _CachingMatcher(base_matcher)
                                case_match_cache.reset_counters()
                                active_matcher = case_match_cache
                            if case_verify_cache is not None:
                                case_verify_cache.reset_counters()
                            if case_revisit_cache is not None:
                                case_revisit_cache.reset_counters()
                            if no_preload_cache:
                                preloaded_arg = None
                            else:
                                if case_preloaded is None:
                                    spec = load_session(case['session'], allow_legacy=True)
                                    case_preloaded = {}
                                    for ag in spec.agents:
                                        ag_data = load_agent_run(ag)
                                        for sm in ag_data['submaps']:
                                            for arr in sm.values():
                                                if isinstance(arr, np.ndarray):
                                                    arr.setflags(write=False)
                                        case_preloaded[ag.agent_id] = ag_data
                                preloaded_arg = case_preloaded
                            cache_arg = desc_cache_dir if variant['mode'] in ('auto', 'hybrid') else None
                            try:
                                report_rec = fuse_session(
                                    case['session'],
                                    fused_dir,
                                    mode=variant['mode'],
                                    revisit_correction=bool(variant['revisit']),
                                    voxel_m=variant.get('voxel_m'),
                                    pixel_step=variant.get('pixel_step'),
                                    dof=int(variant['dof']),
                                    allow_legacy=True,
                                    strict=True,
                                    matcher=active_matcher,
                                    cfg=dict(variant.get('cfg') or {}),
                                    seed=seed,
                                    descriptor_cache_dir=cache_arg,
                                    preloaded=preloaded_arg,
                                    verify_cache=case_verify_cache,
                                    revisit_cache=case_revisit_cache,
                                )
                            except QualityGateError as exc:
                                report_rec = exc.report
                                status_rec = {
                                    'status': 'failed',
                                    'fallback_reason': None,
                                    'reason': str(exc),
                                }

                            jr_stats = (report_rec or {}).get('joint_refinement_stats') or {}
                            if jr_stats.get('fallback_triggered'):
                                status_rec = {
                                    'status': 'fallback',
                                    'fallback_reason': jr_stats.get('fallback_reason'),
                                    'reason': jr_stats.get('fallback_reason'),
                                }

                            # Reuse A3's T_ref_G for depth-only variants (D1, D2, D3, J0).
                            fixed_from = None
                            if vid in ('D1', 'D2', 'D3', 'J0') and a3_eval_path is not None:
                                fixed_from = a3_eval_path
                                if a3_report_path is not None and a3_report_path.is_file():
                                    a3_rep = json.loads(a3_report_path.read_text(encoding='utf-8'))
                                    for aid, info in (report_rec.get('agents') or {}).items():
                                        a3_info = (a3_rep.get('agents') or {}).get(aid) or {}
                                        assert info.get('registered') == a3_info.get('registered'), (
                                            f'{vid} changed registered state for {aid} vs A3'
                                        )
                                        if info.get('registered') and vid in ('D1', 'D2', 'D3'):
                                            np.testing.assert_allclose(info['T_G_Ai'], a3_info['T_G_Ai'], atol=1e-9)

                            eval_rec = scorer.score_session(
                                fused_dir,
                                case['data_root'],
                                session_path=case['session'],
                                reference_manifest=case['reference_manifest'],
                                reference_voxel_m=ref_vox,
                                expected_agents=case['expected_agents'],
                                negative_session=case['negative'],
                                fixed_transform_from=fixed_from,
                            )
                            eval_path.write_text(json.dumps(eval_rec, indent=2, allow_nan=False) + '\n', encoding='utf-8')
                            scorer._print_summary(eval_rec)

                            if vid == 'A3' and status_rec['status'] == 'completed':
                                a3_eval_path = eval_path
                                a3_report_path = report_json_path

                            rss_mb, vram_mb = _peak_memory_mb()
                            raw_t = dict((report_rec or {}).get('timings') or {})
                            desc_hits = int(raw_t.get('descriptor_cache_hits', 0))
                            desc_misses = int(raw_t.get('descriptor_cache_misses', 0))
                            match_hits = int(case_match_cache.hits) if not no_match_cache and case_match_cache is not None else 0
                            match_misses = int(case_match_cache.misses) if not no_match_cache and case_match_cache is not None else 0
                            verify_hits = int(raw_t.get('verify_cache_hits', 0))
                            verify_misses = int(raw_t.get('verify_cache_misses', 0))
                            revisit_hits = int(raw_t.get('revisit_cache_hits', 0))
                            revisit_misses = int(raw_t.get('revisit_cache_misses', 0))
                            preload_hit = bool(raw_t.get('preloaded_hit', False))
                            any_hits = preload_hit or any(h > 0 for h in (desc_hits, match_hits, verify_hits, revisit_hits))
                            any_misses = any(m > 0 for m in (desc_misses, match_misses, verify_misses, revisit_misses)) or (not preload_hit)
                            if any_misses and not any_hits:
                                cache_state = 'cold'
                            elif any_hits and not any_misses:
                                cache_state = 'warm'
                            elif any_hits or any_misses:
                                cache_state = 'mixed'
                            else:
                                cache_state = 'n/a'
                            timings_rec = dict(
                                raw_t,
                                match_cache_hits=match_hits,
                                match_cache_misses=match_misses,
                                score_s=float(time.monotonic() - t0_run - raw_t.get('total_s', 0.0)),
                                total_s=float(time.monotonic() - t0_run),
                                peak_ram_mb=rss_mb,
                                peak_vram_mb=vram_mb,
                                cache_state=cache_state,
                            )
                    except Exception as exc:
                        traceback.print_exc()
                        rss_mb, vram_mb = _peak_memory_mb()
                        status_rec = {
                            'status': 'failed',
                            'fallback_reason': None,
                            'reason': f'{type(exc).__name__}: {exc}',
                        }
                        timings_rec = {
                            'total_s': float(time.monotonic() - t0_run),
                            'peak_ram_mb': rss_mb,
                            'peak_vram_mb': vram_mb,
                            'cache_state': 'error',
                        }

                log_path.write_text(log_buf.getvalue(), encoding='utf-8')
                status_path.write_text(json.dumps(status_rec, indent=2) + '\n', encoding='utf-8')
                timings_path.write_text(json.dumps(timings_rec, indent=2) + '\n', encoding='utf-8')
                summary_rows.append(_extract_summary_row(case, variant, seed, status_rec, eval_rec, report_rec, timings_rec, run_dir, out_root))

        del case_preloaded, case_match_cache, case_verify_cache, case_revisit_cache
        gc.collect()
        if 'torch' in sys.modules:
            torch = sys.modules['torch']
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    comp_rows = _build_comparisons(summary_rows, cfg['comparisons'])
    _write_csv(out_root / 'summary.csv', SUMMARY_FIELDS, summary_rows)
    comp_fields = [
        'comparison', 'case_id', 'seed', 'metric', 'better_direction',
        'val_a', 'val_b', 'delta_a_minus_b', 'improved', 'same_connected_count',
        'both_full_reg', 'full_reg_a', 'full_reg_b', 'false_merge_a', 'false_merge_b',
        'connected_a', 'connected_b', 'status_a', 'status_b',
    ]
    _write_csv(out_root / 'comparisons.csv', comp_fields, comp_rows)
    _write_report_md(out_root / 'report.md', cfg, summary_rows, comp_rows)
    print(f'Benchmark complete: {len(summary_rows)} runs -> {out_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
