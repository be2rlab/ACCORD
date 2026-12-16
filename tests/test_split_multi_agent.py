"""Tests for scripts/run_split_multi_agent.py."""
import pytest
import yaml

from accord.artifacts import SCHEMA, SCHEMA_VERSION
from scripts import run_split_multi_agent as split_runner


def test_compute_split_intervals_normal_zero_and_clamped():
    (s1, d1), (s2, d2) = split_runner.compute_split_intervals(180.0, overlap_s=30.0)
    assert (s1, d1) == pytest.approx((0.0, 105.0))
    assert (s2, d2) == pytest.approx((75.0, 105.0))
    assert s1 + d1 - s2 == pytest.approx(30.0)

    (s1_z, d1_z), (s2_z, d2_z) = split_runner.compute_split_intervals(180.0, overlap_s=0.0)
    assert (s1_z, d1_z) == pytest.approx((0.0, 90.0))
    assert (s2_z, d2_z) == pytest.approx((90.0, 90.0))

    # Short sequence clamps overlap to 40% of total duration (8s out of 20s).
    (s1_c, d1_c), (s2_c, d2_c) = split_runner.compute_split_intervals(20.0, overlap_s=30.0)
    assert (s1_c, d1_c) == pytest.approx((0.0, 14.0))
    assert (s2_c, d2_c) == pytest.approx((6.0, 14.0))

    with pytest.raises(ValueError, match='positive'):
        split_runner.compute_split_intervals(0.0, overlap_s=10.0)
    with pytest.raises(ValueError, match='non-negative'):
        split_runner.compute_split_intervals(50.0, overlap_s=-1.0)


def test_write_split_session_yaml_conforms_to_schema(tmp_path):
    out_yaml = split_runner.write_split_session_yaml(tmp_path / 'session.yaml', 'rig_iphone_vio13_split')
    data = yaml.safe_load(out_yaml.read_text(encoding='utf-8'))
    assert data['schema'] == SCHEMA
    assert data['schema_version'] == SCHEMA_VERSION
    assert data['session_id'] == 'rig_iphone_vio13_split'
    assert data['reference_agent_id'] == 'robot_01'
    assert [a['agent_id'] for a in data['agents']] == ['robot_01', 'robot_02']
    assert [a['artifact'] for a in data['agents']] == ['robot_01', 'robot_02']


def test_split_runner_dry_run_on_euroc_fixture(euroc, tmp_path, capsys):
    data_root = euroc(seq='V1_02_medium', frames=40)
    out_dir = tmp_path / 'split_out'
    rc = split_runner.main([
        '--dataset', 'euroc',
        '--sequence', 'V1_02_medium',
        '--data', str(data_root),
        '--out', str(out_dir),
        '--overlap', '0.5',
        '--weights', 'thirdparty/da3_weights/base',
        '--dry-run',
    ])
    assert rc == 0
    assert not out_dir.exists()
    captured = capsys.readouterr().out
    assert 'robot_01=[' in captured and 'robot_02=[' in captured
    assert 'fuse_session.py' in captured
