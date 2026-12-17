"""Tests for P1 multi-agent scorer extensions, ablation hooks, and benchmark runner."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import yaml

from accord.mapper import sim3
from accord.multi_agent import fuse_session
from scripts import benchmark_multi_agent as runner
from scripts import score_session as scorer
from tests.fixtures.multi_agent.build_fixture import generate_fixture


def test_multi_reference_manifest_and_missing_transform_detection(tmp_path):
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    sess = fix_dir / 'data/session_pos.yaml'
    gt_root = fix_dir / 'data/gt'
    ref_man = fix_dir / 'data/reference_manifest.yaml'
    out = tmp_path / 'fused'

    report = fuse_session(
        sess, out, mode='auto', dof=7, revisit_correction=True,
        matcher=runner._DotsMatcher(),
        cfg={'vpr_min_similarity': 0.2, 'vpr_top_k': 3, 'revisit_min_shared': 40},
        seed=0,
    )
    assert report['passed'] is True

    # 1. With reference_manifest: both agents transformed into ref_1 -> valid joint/cross/surface.
    ev_multi = scorer.score_session(
        out, gt_root, session_path=sess, reference_manifest=ref_man,
        expected_agents=['robot_01', 'robot_02'],
    )
    assert ev_multi['joint_multi_agent_ate']['status'] == 'available'
    assert ev_multi['joint_multi_agent_ate']['overall']['rmse_m'] < 0.08
    assert ev_multi['cross_agent_alignment']['status'] == 'available'
    assert ev_multi['surface']['status'] == 'available'
    assert len(ev_multi['surface']['reference_sources']) == 2
    assert ev_multi['surface']['thresholds']['0.20']['f1'] > 0.7

    # 2. Without reference_manifest across two distinct reference frames -> must mark unavailable.
    ev_missing = scorer.score_session(
        out, gt_root, session_path=sess, reference_manifest=None,
        expected_agents=['robot_01', 'robot_02'],
    )
    assert ev_missing['joint_multi_agent_ate']['status'] == 'unavailable'
    assert ev_missing['joint_multi_agent_ate']['reason'] == 'missing_inter_reference_transform'
    assert ev_missing['joint_multi_agent_ate']['overall'] is None
    assert ev_missing['cross_agent_alignment']['status'] == 'unavailable'
    assert ev_missing['surface']['status'] == 'unavailable'
    scorer._print_summary(ev_missing)

    # 3. Wrong/corrupted T_common_ref (identity instead of T_ref1_ref2) must noticeably degrade score!
    bad_man = yaml.safe_load(ref_man.read_text(encoding='utf-8'))
    bad_man['references'][1]['T_common_ref'] = np.eye(4).tolist()
    bad_man_path = fix_dir / 'data/bad_ref_manifest.yaml'
    bad_man_path.write_text(yaml.safe_dump(bad_man, sort_keys=False), encoding='utf-8')
    ev_bad = scorer.score_session(
        out, gt_root, session_path=sess, reference_manifest=bad_man_path,
        expected_agents=['robot_01', 'robot_02'],
    )
    assert ev_bad['joint_multi_agent_ate']['overall']['rmse_m'] > 0.30


def test_scorer_handles_missing_gt_unreliable_orientation_and_negative_session(tmp_path):
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    sess_neg = fix_dir / 'data/session_neg.yaml'
    gt_root = fix_dir / 'data/gt'
    out_neg = tmp_path / 'fused_neg'

    report_neg = fuse_session(
        sess_neg, out_neg, mode='auto', dof=7, revisit_correction=False,
        matcher=runner._DotsMatcher(),
        cfg={'vpr_min_similarity': 0.2, 'vpr_top_k': 3},
        seed=0,
    )
    assert report_neg['registered_agent_count'] == 1
    ev_neg = scorer.score_session(
        out_neg, gt_root, session_path=sess_neg,
        expected_agents=['robot_01', 'robot_03'], negative_session=True,
    )
    assert ev_neg['registration']['status'] == 'negative_clean'
    assert ev_neg['registration']['false_merge_session'] is False
    assert ev_neg['loop_evaluation']['tp'] == 0 and ev_neg['loop_evaluation']['fp'] == 0
    assert ev_neg['joint_multi_agent_ate']['status'] == 'partial'
    scorer._print_summary(ev_neg)

    # Remove robot_01 GT to test missing reference GT handling.
    shutil.rmtree(gt_root / 'euroc/SYNTH_A')
    ev_no_ref_gt = scorer.score_session(
        out_neg, gt_root, session_path=sess_neg,
        expected_agents=['robot_01', 'robot_03'], negative_session=True,
    )
    assert ev_no_ref_gt['cross_agent_alignment']['status'] == 'unavailable'
    assert ev_no_ref_gt['joint_multi_agent_ate']['status'] == 'unavailable'
    scorer._print_summary(ev_no_ref_gt)


def test_ablation_controls_R_D1_D2_D3_invariants(tmp_path):
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    sess = fix_dir / 'data/session_pos.yaml'
    matcher = runner._DotsMatcher()
    base_cfg = {'vpr_min_similarity': 0.2, 'vpr_top_k': 3, 'revisit_min_shared': 40}

    # R: rigid SE(3) per agent keeps unit scale and exact local relative poses.
    rep_r = fuse_session(
        sess, tmp_path / 'out_r', mode='auto', dof=7, revisit_correction=False,
        matcher=matcher,
        cfg=dict(base_cfg, agent_transform_mode='rigid_se3', pcm_mode='off', enable_pose_guided_stage2=False),
        seed=0,
    )
    assert abs(rep_r['agents']['robot_02']['scale'] - 1.0) < 1e-6

    # A3 vs D1 vs D2 vs D3: identical registered agents and identical trajectories (within numerical tol).
    rep_a3 = fuse_session(
        sess, tmp_path / 'out_a3', mode='auto', dof=7, revisit_correction=False,
        matcher=matcher, cfg=dict(base_cfg, pcm_mode='drift', enable_pose_guided_stage2=True), seed=0,
    )
    rep_d1 = fuse_session(
        sess, tmp_path / 'out_d1', mode='auto', dof=7, revisit_correction=True,
        matcher=matcher, cfg=dict(base_cfg, pcm_mode='drift', revisit_scope='intra_agent'), seed=0,
    )
    rep_d2 = fuse_session(
        sess, tmp_path / 'out_d2', mode='auto', dof=7, revisit_correction=True,
        matcher=matcher, cfg=dict(base_cfg, pcm_mode='drift', revisit_scope='all'), seed=0,
    )
    rep_d3 = fuse_session(
        sess, tmp_path / 'out_d3', mode='auto', dof=7, revisit_correction=True,
        matcher=matcher, cfg=dict(base_cfg, pcm_mode='drift', revisit_scope='all', fuse_weighted=False), seed=0,
    )
    assert rep_d1['revisit_stats']['inter_agent_pairs'] == 0
    assert rep_d1['revisit_stats']['intra_agent_pairs'] > 0
    assert rep_d2['revisit_stats']['inter_agent_pairs'] > 0
    for r_other in (rep_d1, rep_d2, rep_d3):
        for aid in ('robot_01', 'robot_02'):
            assert r_other['agents'][aid]['registered'] == rep_a3['agents'][aid]['registered']
            np.testing.assert_allclose(r_other['agents'][aid]['T_G_Ai'], rep_a3['agents'][aid]['T_G_Ai'], atol=1e-9)
            t_a3 = np.loadtxt(tmp_path / 'out_a3/global_trajectories' / f'{aid}.tum')
            t_ot = np.loadtxt(Path(r_other['output_dir']) / 'global_trajectories' / f'{aid}.tum')
            np.testing.assert_allclose(t_ot, t_a3, atol=1e-9)


def test_benchmark_runner_validation_smoke_repeatability_and_resume(tmp_path):
    fix_dir = tmp_path / 'fix'
    bench_yaml = generate_fixture(fix_dir)

    # Unknown config key must fail loudly.
    bad_cfg = yaml.safe_load(bench_yaml.read_text(encoding='utf-8'))
    bad_cfg['unknown_top_key'] = True
    bad_path = tmp_path / 'bad_bench.yaml'
    bad_path.write_text(yaml.safe_dump(bad_cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='Unknown keys'):
        runner.load_benchmark_config(bad_path)

    # Dry-run succeeds.
    assert runner.main(['--config', str(bench_yaml), '--out', str(tmp_path / 'unused'), '--dry-run']) == 0

    # Two independent smoke runs on S..D3 must produce identical registration & metrics within 1e-6.
    out1 = tmp_path / 'smoke1'
    out2 = tmp_path / 'smoke2'
    assert runner.main(['--config', str(bench_yaml), '--out', str(out1)]) == 0
    assert runner.main(['--config', str(bench_yaml), '--out', str(out2)]) == 0

    rows1 = list(csv.DictReader((out1 / 'summary.csv').open(encoding='utf-8')))
    rows2 = list(csv.DictReader((out2 / 'summary.csv').open(encoding='utf-8')))
    loaded_cfg = runner.load_benchmark_config(bench_yaml)
    assert len(rows1) == len(rows2) == len(loaded_cfg['cases']) * len(loaded_cfg['variants'])
    for r1, r2 in zip(rows1, rows2):
        assert r1['case_id'] == r2['case_id'] and r1['variant'] == r2['variant']
        assert r1['status'] == r2['status'] == 'completed'
        assert r1['connected_agents'] == r2['connected_agents']
        for key in ('joint_ate_rmse_m', 'chamfer_mean_m', 'f1_20'):
            if r1[key] and r2[key]:
                assert abs(float(r1[key]) - float(r2[key])) < 1e-6

    # Resume with unchanged inputs succeeds and skips completed runs.
    assert runner.main(['--config', str(bench_yaml), '--out', str(out1), '--resume']) == 0

    # Mutating an input artifact after run -> --resume must refuse mismatched run_signature.
    run_json = fix_dir / 'data/runs/robot_01/run.json'
    rj = json.loads(run_json.read_text(encoding='utf-8'))
    rj['note'] = 'mutated'
    run_json.write_text(json.dumps(rj), encoding='utf-8')
    with pytest.raises(RuntimeError, match='run_signature mismatch'):
        runner.main(['--config', str(bench_yaml), '--out', str(out1), '--resume'])


def test_yaml_unquoted_off_and_caching_matcher_and_solo_voxel(tmp_path):
    # Unquoted YAML 1.1 `off` parses to bool False; resolve_variants must normalize it to 'off'.
    raw_yaml = (
        "defaults:\n"
        "  matcher: dots\n"
        "  seeds: [0]\n"
        "variants:\n"
        "  - id: R\n"
        "    mode: auto\n"
        "    cfg:\n"
        "      pcm_mode: off\n"
        "cases:\n"
        "  - case_id: c1\n"
        "    session: dummy.yaml\n"
        "    data_root: .\n"
        "    capture_type: synthetic\n"
        "    split: dev\n"
        "    expected_agents: [a, b]\n"
        "    negative: false\n"
    )
    cfg_path = tmp_path / 'unquoted_off.yaml'
    cfg_path.write_text(raw_yaml, encoding='utf-8')
    loaded = runner.load_benchmark_config(cfg_path)
    assert loaded['variants'][0]['cfg']['pcm_mode'] == 'off'

    # _CachingMatcher returns bit-identical matches and tracks hits/misses.
    class _CountingDots(runner._DotsMatcher):
        def __init__(self):
            self.calls = 0

        def match(self, a, b):
            self.calls += 1
            return super().match(a, b)

    base = _CountingDots()
    cm = runner._CachingMatcher(base)
    kit_a = {'shape': (10, 10), 'pixels': np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), 'descriptors': np.array([[10.0], [20.0]], np.float32)}
    kit_b = {'shape': (10, 10), 'pixels': np.array([[5.0, 6.0], [7.0, 8.0]], np.float32), 'descriptors': np.array([[20.0], [30.0]], np.float32)}
    m1 = cm.match(kit_a, kit_b)
    m2 = cm.match(kit_a, kit_b)
    np.testing.assert_array_equal(m1, m2)
    assert base.calls == 1
    assert cm.misses == 1 and cm.hits == 1
    cm.reset_counters()
    assert cm.misses == 0 and cm.hits == 0
    m3 = cm.match(kit_a, kit_b)
    np.testing.assert_array_equal(m1, m3)
    assert base.calls == 1 and cm.hits == 1

    # score_solo_session supports reference_voxel_m.
    from accord.mapper.fusion import write_ply
    fix_dir = tmp_path / 'fix'
    generate_fixture(fix_dir)
    ref_ply = fix_dir / 'data/gt/euroc/SYNTH_A/mav0/pointcloud0/data.ply'
    pts = scorer.read_ply(ref_ply)[::4]
    write_ply(fix_dir / 'data/runs/robot_01/map.ply', pts, np.full((len(pts), 3), 128, np.uint8))
    solo_ev = scorer.score_solo_session(
        fix_dir / 'data/session_pos.yaml',
        fix_dir / 'data/gt',
        reference_manifest=fix_dir / 'data/reference_manifest.yaml',
        reference_voxel_m=0.04,
    )
    assert solo_ev['solo_ate_mean_m'] is not None
    assert 'robot_01' in solo_ev['per_agent_surface']
    assert solo_ev['per_agent_surface']['robot_01']['chamfer_mean_m'] >= 0.0


def test_benchmark_runner_caches_vs_nocaches_parity_and_immutability(tmp_path):
    fix_dir = tmp_path / 'fix'
    bench_yaml = generate_fixture(fix_dir)

    out_cached = tmp_path / 'out_cached'
    out_nocache = tmp_path / 'out_nocache'
    assert runner.main(['--config', str(bench_yaml), '--out', str(out_cached), '--cases', 'synth_pos', '--variants', 'R,A3,D2,D3,J']) == 0
    assert runner.main(['--config', str(bench_yaml), '--out', str(out_nocache), '--cases', 'synth_pos', '--variants', 'R,A3,D2,D3,J', '--no-caches']) == 0

    rows_c = list(csv.DictReader((out_cached / 'summary.csv').open(encoding='utf-8')))
    rows_n = list(csv.DictReader((out_nocache / 'summary.csv').open(encoding='utf-8')))
    assert len(rows_c) == len(rows_n) == 5
    for rc, rn in zip(rows_c, rows_n):
        assert rc['variant'] == rn['variant']
        assert rc['status'] == rn['status'] == 'completed'
        assert rc['connected_agents'] == rn['connected_agents']
        assert rc['accepted_constraints'] == rn['accepted_constraints']
        assert rc['rejected_constraints'] == rn['rejected_constraints']
        for key in ('joint_ate_rmse_m', 'cross_ate_nonref_rmse_m', 'chamfer_mean_m', 'f1_20'):
            assert abs(float(rc[key]) - float(rn[key])) < 1e-9

    # Verify cache telemetry: D3 reuses D2 revisit, A3 hits verify cache, --no-caches is purely cold.
    t_a3_c = json.loads((out_cached / 'synth_pos/A3/0/timings.json').read_text(encoding='utf-8'))
    t_d3_c = json.loads((out_cached / 'synth_pos/D3/0/timings.json').read_text(encoding='utf-8'))
    assert t_a3_c['preloaded_hit'] is True
    assert t_a3_c['verify_cache_hits'] > 0
    assert t_d3_c['revisit_cache_hits'] == 1
    assert t_d3_c['revisit_cache_misses'] == 0

    for var in ('R', 'A3', 'D2', 'D3', 'J'):
        tn = json.loads((out_nocache / f'synth_pos/{var}/0/timings.json').read_text(encoding='utf-8'))
        assert tn['cache_state'] == 'cold'
        assert tn['preloaded_hit'] is False
        assert tn['verify_cache_hits'] == 0
        assert tn['revisit_cache_hits'] == 0
        assert tn['match_cache_hits'] == 0
