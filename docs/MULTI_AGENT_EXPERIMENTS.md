# ACCORD Multi-Agent Mapping — Experiment Report & Hypothesis Verdicts

**Scope**: Execution and empirical verification of Phases P0–P4 from [ACCORD_MULTI_AGENT_RESEARCH_CONTRACT.md](ACCORD_MULTI_AGENT_RESEARCH_CONTRACT.md) on branch `cuong/multi-agent-mapping` (baseline commit `3f21fa8b48a4d1222ac0c54950fb2fd7d6d86de7`).  
**Companion specification**: [MULTI_AGENT_MAPPING.md](MULTI_AGENT_MAPPING.md) (updated for P0 doc-vs-code reconciliation, P1–P3 implementation, and Group-2 GPU/caching optimizations).

---

## Executive Summary

| Hypothesis | Question | Verdict (Contract Label) | Summary Evidence |
|---|---|---|---|
| **H1** (`A2–A1`, `A3–A2`) | Does drift-adaptive PCM + Stage-2 pose-guided refinement/pruning help under trajectory drift? | **được hỗ trợ** | `A2–A1` recovers full registration on `vio01_cross_device` (`1/2 -> 2/2`), improves Joint ATE in `7/8` positive cases (`-0.0963 m` all, `-0.0610 m` both-full-reg `n=7`), and lifts `loop_recall_cand` in `8/8` cases (`+0.3567`). `A3–A2` rescues `1,094` newly discovered + `150` reclaimed loops, improves Joint ATE `6/8` (`-0.1062 m`), Cross ATE `6/8` (`-0.1557 m`), Chamfer `6/8` (`-0.0058 m`), F1@20cm `6/8` (`+0.0139`), and `loop_recall_cand` `8/8` (`+0.1405`) at `+35.4 s` mean Stage-2 cost. |
| **H2** (`D2–D1`, `D2–D3`) | How much do cross-agent observations (`D2`) improve surface geometry vs intra-agent-only (`D1`) and unweighted voxels (`D3`)? | **kết quả trái chiều** | Adding `15,367–30,380` inter-agent revisit pairs (`D2–D1`) preserves exact `A3` poses (`0.0000 m` delta ATE), improves F1@20cm on `4/8` cases (strongest on `vio13` `+0.0128`/`+0.0117`, mean `+0.0019`), and improves Chamfer on `4/8` cases (`euroc_*`, `vio13_*`), but slightly worsens Chamfer on `vio01`/`vio11` (`mean +0.0008 m`) and adds `+44.0 s`. Weighted vs unweighted voxel fusion (`D2–D3`) differs by `<= 0.0003` F1 and `0.0000 m` mean Chamfer. |
| **H3** (`U–A3`) | Does uncertainty-aware Mahalanobis PCM improve loop selection vs drift-adaptive PCM? | **kết quả trái chiều** | Achieves identical `8/8` full registration and `0/3` false merges with calibrated chi-square quantiles (`d2` p50 `0.73–4.65`, p95 `4.18–17.36 < 18.475`, `0` clique step-limit hits). Cross ATE improves `5/8` (`vio13_3agent -0.0046 m`, `vio01 -0.0014 m`), but `vio11_cross_device` (`+0.0205 m`) and `vio11_4agent` (`+0.0086 m`) regress (`mean +0.0037 m` Joint ATE). Critically, `98.16%–99.71%` of pair checks used the SPD proxy model rather than measured OpenVINS covariances. |
| **H4** (`J–D2`, `J–J0`, `UJ–U`) | Does joint Sim(3) pose + per-image log-depth refinement beat sequential pose-then-depth (`D2`)? | **kết quả trái chiều** | `0` fallbacks (`8/8` monotonic objective drops). Compared to `D2`, `J` improves Cross ATE `5/8` (`mean -0.0106 m`, `vio01 -0.0981 m`), Joint ATE `4/8` (`mean -0.0047 m`, `vio01 -0.0418 m`), Coverage@20cm `7/8` (`+0.0086`), and runs `-32.1 s` faster (`8/8`). However, `J` loses Chamfer `5/8` (`mean +0.0004 m`, winning `-0.0163 m` on `vio01`) and loses F1@20cm `6/8` (`mean -0.0097`) under the `2,000`-pair sampling budget. Against locked-pose `J0`, unlocking poses (`J–J0`) improves F1@20cm `7/8` (`+0.0030`) and Chamfer `5/8` (`-0.0024 m`). |

**Explicit Coverage Disclosures**:
1. **Seeds run**: Real-data benchmark executed **1 seed (`seed = 0`)** across all 11 cases × 15 variants (`165` total runs in [../runs/ma_eval/summary.csv](../runs/ma_eval/summary.csv)); seeds `1` and `2` were omitted per user-approved scope reduction (`defaults.seeds: [0]` in `config/multi_agent/benchmark.local.yaml`), so cross-seed variance on real scenes is unmeasured.
2. **Synthetic vs Real separation**: Synthetic CPU fixture runs ([../runs/ma_smoke_p3/summary.csv](../runs/ma_smoke_p3/summary.csv)) are reported strictly in their own section and never mixed into real-data aggregates.
3. **Online ROS 2 status**: Unit regression for ROS 2 nodes passed (`15 passed`), whereas online multi-agent ROS 2 bag-replay latency, throughput, backlog, and drop metrics remain **`blocked / unverified`** due to the absence of a live/replay multi-agent bag benchmark harness.

---

## 1. P0 Baseline Freeze & Code-vs-Documentation Reconciliation

### 1.1 Environment, Weights & Baseline State

Recorded in [../runs/ma_eval/p0_baseline/baseline_record.json](../runs/ma_eval/p0_baseline/baseline_record.json) before any source edits:

- **Git baseline**: Branch `cuong/multi-agent-mapping`, HEAD commit `3f21fa8b48a4d1222ac0c54950fb2fd7d6d86de7`.
- **Host hardware**: 16-thread CPU (`AMD Ryzen 7 7840HS`), `27,227 MiB` system RAM, NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM, driver `595.112.07`, CUDA `12.6.3` in container).
- **Container / library versions**: Python `3.10.12`, NumPy `1.26.4`, SciPy `1.15.3`, OpenCV `4.9.0`, PyTorch `2.13.0+cu126`, PyYAML `5.4.1`, pytest `7.4.4`.
- **Model weights (read-only)**:
  - `thirdparty/accelerated_features/weights/xfeat.pt`: `6,247,949` bytes, sha256 `0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b`
  - `thirdparty/accelerated_features/weights/xfeat-lighterglue.pt`: `10,820,795` bytes, sha256 `766102df37f11189efe5b0811d1f47c72b22629b79bfabfcfff9d2a2f84654b8`
  - DA3 weights (`base` and `giant`): present on disk.
- **Read-only source integrity audit**: SHA-256 verification of all `136` tracked input artifacts (`20` local run artifact bundles, `11` session YAMLs, and `8` reference PLYs) against `baseline_record.json` completed after all experiments with **`136/136` matched and `0` mismatches**.
- **Baseline tests (before edits)**:
  - `./accord test` ([../runs/ma_eval/p0_baseline/pytest_accord.log](../runs/ma_eval/p0_baseline/pytest_accord.log)): **`263 passed`**
  - ROS 2 tests ([../runs/ma_eval/p0_baseline/pytest_ros2.log](../runs/ma_eval/p0_baseline/pytest_ros2.log)): **`15 passed`**
- **Baseline v3 `euroc_room1` run** ([../runs/ma_eval/p0_baseline/euroc_room1_v3/evaluation.json](../runs/ma_eval/p0_baseline/euroc_room1_v3/evaluation.json)):
  - Constraints: `679` candidates -> `352` accepted / `323` rejected (`0` deferred)
  - Joint ATE RMSE: `0.0310 m` (`0.03098 m`, `robot_01 = 0.0316 m`, `robot_02 = 0.0299 m`, orientation `1.1359 deg`)
  - Raw un-voxelized baseline surface score (raw `reference_ply`, prior to P1 fixed `0.02 m` reference voxelization): Accuracy `0.0871 m`, Completeness `0.8417 m`, Chamfer `0.4644 m`, F1@20cm `0.6376`.

### 1.2 Two P0 Code-vs-Documentation Discrepancies Reconciled

Inspection of `src/accord/multi_agent/pcm.py`, `src/accord/multi_agent/registration.py`, `src/accord/multi_agent/fusion.py`, and `docs/MULTI_AGENT_MAPPING.md` at `3f21fa8` revealed two behavioral differences that are now documented in [MULTI_AGENT_MAPPING.md](MULTI_AGENT_MAPPING.md):

1. **PCM cycle check & clique search**: `pcm_consistent_sets()` does not evaluate flat fixed thresholds via exact max-clique; it checks a **drift-adaptive Sim(3) loop cycle** (`drift_m_per_m = 0.025 m/m`, `drift_deg_per_m = 0.08 deg/m`, capped at `+18 deg` added to `0.5 m / 15 deg / 0.15`) and solves clique selection via a **step-bounded Tomita clique finder** (`max_steps = 50000`) with early exit.
2. **Post-solve cross-agent revisit order**: Cross-agent revisit depth agreement in `fusion.py` runs **after** global graph optimization (and Stage-2 refinement/pruning), using depth-map agreement (`revisit.py`) at fixed poses rather than feeding depth residuals back into the Sim(3) pose graph — which directly motivates `P3` (`joint_refinement.py`).

---

## 2. Methodology, Additions & Frozen Experimental Controls

### 2.1 Scorer (`scripts/score_session.py`) & Benchmark Runner (`scripts/benchmark_multi_agent.py`)

- **Rigid SE(3)-only Trajectory Metrics**:
  - **Solo ATE**: independent rigid SE(3) Umeyama alignment per local run (never Sim(3) scale fitting).
  - **Joint ATE**: single global rigid SE(3) alignment over all GT-matched trajectory poses across registered agents; reported both pooled across all poses (`joint_ate_rmse_m`) and as macro agent mean (`joint_ate_agent_mean_m`), alongside median, p95, max, `match_ratio`, and excluded agent list.
  - **Cross-agent ATE**: rigid SE(3) alignment fitted strictly on `reference_agent_id` (`global -> ref`), then evaluated on all non-reference registered agents (`cross_ate_nonref_rmse_m`, `cross_ate_nonref_agent_mean_m`).
  - **Pairwise alignment rule**: matched timestamps evaluated on identical pose sets (`±20 ms` association); rigid SE(3) enforced everywhere.
- **Registration & Loop Accounting**:
  - Explicitly distinguishes graph connectivity (`connected_agents`) from **correctly registered agents** (`correctly_registered_agents`), defined a priori as non-reference agents within `<= 2.0 m` translation and `<= 20.0 deg` rotation relative to reference-aligned GT, plus session-level `false_merge_session` on negative cases (`connected > 1` or registered non-ref).
  - `loop_evaluation` evaluates verified candidate constraints **against independent GT submap poses** (`loop_precision`, `loop_recall_cand`, `tp`, `fp`, `tn`, `fn`), never using PCM decisions as labels, with explicit denominator `loop_denom_scope`.
- **Fixed-Voxel Surface Evaluation & Multi-Reference Manifest**:
  - Surface metrics (`acc_mean_m`, `comp_mean_m`, symmetric `chamfer_mean_m`, `precision/recall/f1` at `5/10/20/50 cm`, `dropped_point_ratio`, `coverage_20cm`) share fixed `reference_voxel_m = 0.02 m` (downsampling reference PLYs consistently across variants via `_REF_CLOUD_CACHE`), matching GT crop region and sampling. Notice this explains why P1 `A3` Chamfer on `euroc_room1` (`0.3248 m`, `F1@20cm = 0.7269`) differs from the raw un-voxelized P0 score (`0.4644 m`, `F1@20cm = 0.6376`) even on identical fused clouds.
  - `vio03_vio04` uses `--reference-manifest` ([../config/multi_agent/references/vio03_vio04.reference.yaml](../config/multi_agent/references/vio03_vio04.reference.yaml)) validated by independent rigid LiDAR-to-LiDAR ICP between `vio03` and `vio04` references (`alignment_error_m = 0.0776 m`, `alignment_rmse_m = 0.0971 m`, overlapping 20cm `55.3%`, agreement within `0.114 m / 0.595 deg`), transforming both PLYs and GT trajectories into `vio03_reference` before `0.02 m` deduplication.

### 2.2 P2 Uncertainty-Aware PCM (`src/accord/multi_agent/pcm.py`, `src/accord/mapper/matching.py`)

When `pcm_mode = uncertainty` (`U`, `UJ`):
1. **Canonical Sim(3) cycle**: Both constraints are canonicalized (`agent_a < agent_b`, inverting `M` and pushing covariance via `Ad(M) @ Sigma @ Ad(M)^T`), then evaluated along the directed loop `C = inv(A1) @ A2 @ M2 @ inv(B2) @ B1 @ inv(M1)` and `r = sim3.log(C) ∈ ℝ^7` (right-tangent order `[t(3), ω(3), σ(1)]`, units `[m, rad, log-scale]`).
2. **Tangent-space covariance transport**: First-order propagation maps `Σ_A`, `Σ_B`, `Σ_M1`, `Σ_M2` into the cycle tangent space via `J_r^{-1}(r)` and `sim3.adjoint(...)`.
3. **SPD Proxy Covariance Model (`source = 'proxy'`)**: Source submaps and visual matches in these datasets do not store `7x7` measured OpenVINS covariances, so **98.16%–99.71%** of real-data checks use the documented diagonal SPD proxy model (`sigma_odom` + `sigma_match`, independent right-tangent axes, frozen default parameters in `DEFAULT_UNCERTAINTY_PCM_CFG`):
   - **Odometry segment** `(arc_m = s_b - s_a)` plus sequential local graph edge variance `chain_var[:6]`:
     - translation (`m`): `floor = 0.05`, random-walk `0.02 / sqrt(m)`, linear drift `0.015 m/m`
     - rotation (`deg`): `floor = 1.0°`, random-walk `0.15° / sqrt(m)`, linear drift `0.05° / m`
     - scale (`log`): `floor = 0.015`, random-walk `0.005 / sqrt(m)`
   - **Visual match** using `inliers`, `reprojection_rmse_px`, `depth_log_spread` (extracted in `matching.py`), `depth_median_m`, `baseline_m`, `focal_px`, `n_scale = sqrt(max(inliers, 1)/30)`:
     - translation (`m`): `hypot3(0.08, 1.5 * d_med * reproj / (focal_px * n_scale), 0.5 * d_err * max(baseline, 0.5))`
     - rotation (`deg/rad`): `hypot(1.5°, 2.0 * reproj / (focal_px * n_scale))`
     - scale (`log`): `hypot(0.02, 0.6 * d_err / n_scale)`
   - **Critical attribution**: Because `proxy_fraction = 0.9816–0.9971`, variant `U` tests this parametric heuristic proxy uncertainty model, **not** raw OpenVINS filter covariances.
4. **Conditioned Mahalanobis Solve & Frozen Threshold**: Symmetric PSD-conditioned solve (`_UNIT_SCALES = [0.1 m, 1°, 0.02 log-scale]`, eigenvalue clamp `[1e-4, 1e4]`), guarded by safety caps (`4.5 m / 30° / 0.20` log-scale) and frozen threshold **`chi2_threshold = 18.475`** (`χ²(df=7, p=0.99)`).

### 2.3 P3 Joint Sim(3) Pose + Per-Image Log-Depth Refinement (`src/accord/multi_agent/joint_refinement.py`)

- **Variables**: 7-DoF Sim(3) submap poses `X` (gauge fixed at reference root) + per-image scalar log-depth corrections `c_f` keyed by frame ID across overlapping windows (`|c_f| <= 0.5`), where corrected depth is `z_corr = z_raw * exp(-c_f) * s_node`.
- **Objective**:
  `E(X, c) = E_graph(X) + λ_d Σ w_k ρ_Huber(r_k(X, c) / σ_d) + λ_c Σ 0.5 (c_f / σ_c)^2`,
  preserving all accepted graph constraints (odometry, gravity prior, revisit-scale prior, inter-agent Sim(3) loops), Huber `δ = 2.0`, `λ_d = 1.0`, `λ_c = 1.0`, `σ_c = 0.15`.
- **Sampling & Projection**: Downsampled (`shrink = 2`), sky/invalid-masked two-pass symmetric proximity-capped correspondences (`joint_max_cand_per_frame = 24`, `joint_max_pairs_per_frame = 12`, `joint_max_total_pairs = 4000` -> `2000` bidirectional frame pairs × `128` directional samples = up to `256,000` residuals; `joint_outer_iters = 3`, `joint_inner_iters = 8` sparse LM).
- **DEV Calibration Before TEST Freeze**:
  - Initial default `joint_sigma_d = 0.05` over-weighted depth residuals by `10x–22x` vs graph residuals on DEV cases (`euroc_room1` ATE `0.0310 -> 0.0409 m`; `neg_v1_beerlab` diverged slightly `1064.9 -> 1203.2`, ATE `0.0413 -> 0.0845 m`).
  - Calibrated **once on DEV only** to **`joint_sigma_d = 0.15`** (matching 15% monocular depth spread and balancing `σ_c = 0.15`), yielding monotonic cost reduction on all 6 DEV cases (`euroc_room1` ATE `0.0316 m`, `neg_v1_beerlab` `230.5 -> 206.3`), then **permanently frozen** before running any TEST sequence.

### 2.4 Group-2 Performance Optimizations & Cache Controls

Before the clean `runs/ma_eval` benchmark, Group-2 optimizations were implemented and verified without altering outputs:
1. **PyTorch CUDA batch projection** in `revisit._project_group_torch` and `joint_refinement._project_one_to_targets_torch` (with exact IEEE-even sort median matching `np.nanmedian` and automatic CPU fallback via `ACCORD_REVISIT_DEVICE=cpu` / `ACCORD_JOINT_DEVICE=cpu`). Verified bit/tolerance-exact (`tests/test_gpu_projection_parity.py`: **4 passed in 1.99 s** on CUDA).
2. **Read-only caches + cold-cache toggle**: Shared read-only `preloaded` submap dict per case, bit-identical `(pair, seed)` `VerifyCache` for PnP RANSAC (`cv2.setRNGSeed`), and `(poses_hash, scope)` `RevisitCache` enabling `D3` to reuse exact `D2` revisit corrections when poses match. `--no-caches` bypasses all caches for audited cold-start timings.

---

## 3. Frozen Recording-Disjoint Case Inventory (DEV & TEST)

The 11 real-data cases (`6 DEV`, `5 TEST`) are strictly recording-disjoint (`{V1_01, V1_02, V2_01, beerlab, vio11}` in DEV vs `{vio01, vio03, vio04, vio13}` in TEST). The legacy `euroc_disjoint` (`V1_01 + V2_01`) session is intentionally **excluded** from negative benchmarks because `V1_01` and `V2_01` revisit the same physical ETH Vicon room (merely rearranged objects), making zero overlap invalid.

| Case ID | Split | Capture Type | Device IDs | Recording IDs | Submaps | Duration (s) | Overlap (s) | Expected Agents | Negative |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `euroc_room1` | dev | `multi_pass` | `euroc_vi_sensor` | `V1_01_easy, V1_02_medium` | 145 | 221.5 | unknown | 2 (`robot_01, robot_02`) | No |
| `euroc_v1_split` | dev | `split_recording` | `euroc_vi_sensor` | `V1_01_easy` | 112 | 172.4 | 34.9 | 2 (`robot_01, robot_02`) | No |
| `vio11_cross_device` | dev | `same_rig` | `rig_iphone, rig_android` | `vio11` | 249 | 422.0 | 209.7 | 2 (`iphone, samsung`) | No |
| `vio11_4agent` | dev | `same_rig_and_split` | `rig_iphone, rig_android` | `vio11` | 260 | 487.6 | 32.7 | 4 (`iphone_{1,2}, samsung_{1,2}`) | No |
| `neg_v1_beerlab` | dev | `disjoint_negative` | `euroc_vi_sensor, ros2_camera` | `V1_01_easy, rosbag_beerlab_test` | 171 | 280.4 | 0.0 | 2 (`robot_01, robot_beerlab`) | **Yes** |
| `neg_v2_vio11` | dev | `disjoint_negative` | `euroc_vi_sensor, rig_android` | `V2_01_easy, vio11` | 197 | 320.0 | 0.0 | 2 (`robot_03, samsung`) | **Yes** |
| `vio01_cross_device` | test | `same_rig` | `rig_iphone, rig_android` | `vio01` | 209 | 335.6 | 117.2 | 2 (`iphone, samsung`) | No |
| `vio03_vio04` | test | `independent_walks` | `rig_iphone, rig_android` | `vio03, vio04` | 289 | 548.8 | unknown | 2 (`vio03_iphone, vio04_samsung`) | No |
| `vio13_cross_device` | test | `same_rig` | `rig_iphone, rig_android` | `vio13` | 366 | 582.9 | 264.7 | 2 (`iphone, samsung`) | No |
| `vio13_3agent` | test | `same_rig_and_split` | `rig_iphone, rig_android` | `vio13` | 371 | 590.6 | 5.8 | 3 (`robot_01, robot_02, samsung`) | No |
| `neg_vio01_vio13` | test | `disjoint_negative` | `rig_iphone, rig_android` | `vio01, vio13` | 267 | 435.4 | 0.0 | 2 (`iphone, samsung`) | **Yes** |

---

## 4. Synthetic CPU Fixture Results (Isolated from Real Data)

Executed on CPU ([../tests/fixtures/multi_agent/benchmark.yaml](../tests/fixtures/multi_agent/benchmark.yaml), output in [../runs/ma_smoke_p3/summary.csv](../runs/ma_smoke_p3/summary.csv)):

| Case | Variant | Status | Reg | Joint ATE (m) | Cross ATE (m) | Chamfer (m) | F1@20cm | Acc/Rej | Loop P / R | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_pos` | `S` (solo mean) | completed | 0/2 | — (solo `0.0167`) | — | — | — | — | — | 0.011 |
| `synth_pos` | `R` (rigid SE3) | completed | 2/2 | 0.0728 | 0.1662 | 0.5004 | 0.2247 | 15/0 | 0.800 / 1.000 | 0.392 |
| `synth_pos` | `A0` / `A1` / `A2` | completed | 2/2 | 0.0233 | 0.0385 | 0.1284 | 0.7766 | 15/0 | 0.800 / 1.000 | ~0.39–0.41 |
| `synth_pos` | `A3` (Stage-2) | completed | 2/2 | 0.0221 | 0.0366 | 0.1286 | 0.7894 | 18/0 | 0.722 / 1.000 | 0.561 |
| `synth_pos` | `G5` / `G7` | completed | 2/2 | 0.0207 / 0.0303 | 0.0343 / 0.0572 | 0.1281 / 0.1502 | 0.7907 / 0.7458 | 18/0 | 0.722 / 1.000 | 0.549 / 0.541 |
| `synth_pos` | `D1` / `D2` / `D3` | completed | 2/2 | 0.0221 | 0.0366 | 0.1406 / 0.1470 / 0.1470 | 0.7655 / 0.7583 / 0.7583 | 18/0 | 0.722 / 1.000 | 0.579–0.658 |
| `synth_pos` | `U` (P2) | completed | 2/2 | 0.0221 | 0.0366 | 0.1285 | 0.7895 | 18/0 | 0.722 / 1.000 | 0.661 |
| `synth_pos` | `J0` (P3 locked) | completed | 2/2 | 0.0221 | 0.0366 | 0.1516 | 0.7484 | 18/0 | 0.722 / 1.000 | 1.163 |
| `synth_pos` | `J` / `UJ` (P3) | completed | 2/2 | 0.0220 / 0.0221 | 0.0366 / 0.0367 | 0.1287 / 0.1289 | 0.7700 / 0.7699 | 18/0 | 0.722 / 1.000 | 1.430 / 1.457 |
| `synth_neg` | `R..UJ` (all 14) | completed | 1/2 | `2.5e-10` (`7.1e-4` on `J/UJ`) | — | 0.1118–0.1196 | 0.7993–0.8404 | **0/15** | `false_merge = False` | 0.10–0.40 |

- **Dual-run CPU determinism & tamper rejection verification**: Running `benchmark_multi_agent.py` twice independently on the CPU fixture with `seed = 0` (`30` runs total) produced **`30/30` identical registration decisions, identical accepted/rejected constraint IDs, and `max |diff| = 0.00e+00`** across all numeric metrics. Modifying an input file byte invalidated the stored signature and raised `RuntimeError: run_signature mismatch` on `--resume` as required.

---

## 5. Real-Data Benchmark Results (DEV & TEST, Seed 0)

Across all **165** real-data runs (`11` cases × `15` variants × `1` seed in [../runs/ma_eval/summary.csv](../runs/ma_eval/summary.csv)):
- **Run status breakdown**: **`155 completed`**, **`10 failed`**, **`0 fallback`**, **`0 blocked`**.
- **All 10 failures are expected safety rejections** on the two unguarded baseline configurations lacking PCM (`QualityGateError: registration RMSE > 0.5 m`):
  - **`R` (`rigid_se3`, `pcm_mode=off`) failed 6/8 positive cases**: `vio11_cross_device` (`5.795 m`), `vio11_4agent` (`6.219 m`), `vio01_cross_device` (`2.743 m`), `vio03_vio04` (`1.084 m`), `vio13_cross_device` (`2.549 m`, only `1/2` reg), `vio13_3agent` (`4.008 m`, only `1/3` reg).
  - **`A0` (`submap_sim3`, `pcm_mode=off`) failed 4/8 positive cases**: `vio11_cross_device` (`4.740 m`), `vio11_4agent` (`2.493 m`, only `2/4` reg), `vio01_cross_device` (`2.718 m`), `vio13_3agent` (`3.655 m`).
  - **Every PCM-enabled variant (`A1, A2, A3, G5, G7, D1, D2, D3, U, J0, J, UJ`) passed quality gates `11/11` cases (`100%`)**, and **`A2` through `UJ` achieved `8/8` (`100%`) full agent registration** on positive cases (`A1` achieved `7/8`, missing 1 agent on `vio01_cross_device`).

### 5.1 Solo (`S`) Baselines

| Case | Split | Per-Agent Solo ATE RMSE (m) | Solo Agent Mean (m) | Solo Surface (Chamfer / F1@20 / Cov@20) | Evidence |
|---|---|---|---|---|---|
| `euroc_room1` | dev | `robot_01: 0.0415`, `robot_02: 0.0444` | 0.0429 | `0.366 m / 0.690 / 0.554` | [S/0](../runs/ma_eval/euroc_room1/S/0) |
| `euroc_v1_split` | dev | `robot_01: 0.0357`, `robot_02: 0.0887` | 0.0622 | `0.469 m / 0.592 / 0.436` | [S/0](../runs/ma_eval/euroc_v1_split/S/0) |
| `vio11_cross_device` | dev | `iphone: 0.2774`, `samsung: 0.2840` | 0.2807 | `0.156 m / 0.796 / 0.994` | [S/0](../runs/ma_eval/vio11_cross_device/S/0) |
| `vio11_4agent` | dev | `iphone_1: 0.2416`, `iphone_2: 0.2423`, `samsung_1: 0.2413`, `samsung_2: 0.2297` | 0.2387 | `0.163 m / 0.805 / 0.919` | [S/0](../runs/ma_eval/vio11_4agent/S/0) |
| `neg_v1_beerlab` | dev | `robot_01: 0.0415`, `robot_beerlab: missing_groundtruth` | 0.0415 | `0.410 m / 0.645 / 0.510` | [S/0](../runs/ma_eval/neg_v1_beerlab/S/0) |
| `neg_v2_vio11` | dev | `robot_03: 0.0662`, `samsung: 0.2840` | 0.1751 | `0.268 m / 0.739 / 0.756` | [S/0](../runs/ma_eval/neg_v2_vio11/S/0) |
| `vio01_cross_device` | test | `iphone: 0.8806`, `samsung: 0.4228` | 0.6517 | `0.626 m / 0.602 / 0.615` | [S/0](../runs/ma_eval/vio01_cross_device/S/0) |
| `vio03_vio04` | test | `vio03_iphone: 1.2329`, `vio04_samsung: 0.5103` | 0.8716 | N/A (pre-existing reference solo PLY missing) | [S/0](../runs/ma_eval/vio03_vio04/S/0) |
| `vio13_cross_device` | test | `iphone: 1.1573`, `samsung: 1.5437` | 1.3505 | N/A (pre-existing reference solo PLY missing) | [S/0](../runs/ma_eval/vio13_cross_device/S/0) |
| `vio13_3agent` | test | `robot_01: 0.6885`, `robot_02: 0.7229`, `samsung: 1.5437` | 1.0184 | N/A (pre-existing reference solo PLY missing) | [S/0](../runs/ma_eval/vio13_3agent/S/0) |
| `neg_vio01_vio13` | test | `iphone: 0.8806`, `samsung: 1.5437` | 1.2121 | `1.134 m / 0.400 / 0.352` | [S/0](../runs/ma_eval/neg_vio01_vio13/S/0) |

### 5.2 Positive DEV Split Results (4 Cases × 14 Fusion Variants)

*Entries marked `(!fail)` triggered `QualityGateError: registration RMSE > 0.5 m`; surface/ATE values remain scored on their emitted directories for diagnostic completeness.*

| Case | Variant | Reg | Joint ATE (m) | Cross ATE (m) | Chamfer (m) | F1@20cm | Cov@20cm | Acc/Rej | Time (s) | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `euroc_room1` | `R` | 2/2 | 0.044 | 0.051 | 0.328 | 0.724 | 0.608 | 220/240 | 42.71 | [dir](../runs/ma_eval/euroc_room1/R/0) |
| `euroc_room1` | `A0` | 2/2 | 0.033 | 0.031 | 0.325 | 0.726 | 0.608 | 220/240 | 18.79 | [dir](../runs/ma_eval/euroc_room1/A0/0) |
| `euroc_room1` | `A1` | 2/2 | 0.033 | 0.032 | 0.325 | 0.726 | 0.608 | 201/259 | 18.17 | [dir](../runs/ma_eval/euroc_room1/A1/0) |
| `euroc_room1` | `A2` | 2/2 | 0.033 | 0.031 | 0.325 | 0.726 | 0.608 | 216/244 | 19.38 | [dir](../runs/ma_eval/euroc_room1/A2/0) |
| `euroc_room1` | `A3` | 2/2 | 0.031 | 0.030 | 0.325 | 0.727 | 0.609 | 352/323 | 66.25 | [dir](../runs/ma_eval/euroc_room1/A3/0) |
| `euroc_room1` | `G5` / `G7` | 2/2 | 0.031 / 0.031 | 0.031 / 0.030 | 0.325 / 0.325 | 0.727 / 0.727 | 0.609 / 0.608 | 350/323 / 351/323 | 60.17 / 59.93 | [G7](../runs/ma_eval/euroc_room1/G7/0) |
| `euroc_room1` | `D1` | 2/2 | 0.031 | 0.030 | 0.322 | 0.724 | 0.606 | 352/323 | 101.24 | [dir](../runs/ma_eval/euroc_room1/D1/0) |
| `euroc_room1` | `D2` | 2/2 | 0.031 | 0.030 | 0.322 | 0.724 | 0.607 | 352/323 | 137.55 | [dir](../runs/ma_eval/euroc_room1/D2/0) |
| `euroc_room1` | `D3` | 2/2 | 0.031 | 0.030 | 0.322 | 0.724 | 0.607 | 352/323 | 61.51 | [dir](../runs/ma_eval/euroc_room1/D3/0) |
| `euroc_room1` | `U` | 2/2 | 0.031 | 0.030 | 0.325 | 0.727 | 0.609 | 352/323 | 75.67 | [dir](../runs/ma_eval/euroc_room1/U/0) |
| `euroc_room1` | `J0` | 2/2 | 0.031 | 0.030 | 0.325 | 0.726 | 0.608 | 352/323 | 135.49 | [dir](../runs/ma_eval/euroc_room1/J0/0) |
| `euroc_room1` | `J` | 2/2 | 0.032 | 0.030 | 0.325 | 0.726 | 0.608 | 352/323 | 107.70 | [dir](../runs/ma_eval/euroc_room1/J/0) |
| `euroc_room1` | `UJ` | 2/2 | 0.032 | 0.030 | 0.325 | 0.726 | 0.608 | 352/323 | 122.93 | [dir](../runs/ma_eval/euroc_room1/UJ/0) |
| `euroc_v1_split` | `R` | 2/2 | 0.073 | 0.105 | 0.417 | 0.636 | 0.503 | 189/91 | 29.64 | [dir](../runs/ma_eval/euroc_v1_split/R/0) |
| `euroc_v1_split` | `A0` | 2/2 | 0.051 | 0.061 | 0.421 | 0.612 | 0.483 | 189/91 | 18.67 | [dir](../runs/ma_eval/euroc_v1_split/A0/0) |
| `euroc_v1_split` | `A1` | 2/2 | 0.049 | 0.060 | 0.426 | 0.606 | 0.483 | 163/117 | 14.64 | [dir](../runs/ma_eval/euroc_v1_split/A1/0) |
| `euroc_v1_split` | `A2` | 2/2 | 0.050 | 0.061 | 0.425 | 0.606 | 0.483 | 176/104 | 15.34 | [dir](../runs/ma_eval/euroc_v1_split/A2/0) |
| `euroc_v1_split` | `A3` | 2/2 | 0.050 | 0.060 | 0.425 | 0.608 | 0.484 | 290/127 | 63.69 | [dir](../runs/ma_eval/euroc_v1_split/A3/0) |
| `euroc_v1_split` | `G5` / `G7` | 2/2 | 0.052 / 0.048 | 0.065 / 0.058 | 0.426 / 0.424 | 0.607 / 0.608 | 0.484 / 0.484 | 291/127 / 290/127 | 58.42 / 58.97 | [G7](../runs/ma_eval/euroc_v1_split/G7/0) |
| `euroc_v1_split` | `D1` / `D2` / `D3` | 2/2 | 0.050 | 0.060 | 0.417 / 0.416 / 0.416 | 0.625 / 0.629 / 0.629 | 0.494 / 0.496 / 0.497 | 290/127 | 82.15 / 103.27 / 59.17 | [D2](../runs/ma_eval/euroc_v1_split/D2/0) |
| `euroc_v1_split` | `U` | 2/2 | 0.050 | 0.060 | 0.425 | 0.608 | 0.484 | 290/127 | 68.88 | [dir](../runs/ma_eval/euroc_v1_split/U/0) |
| `euroc_v1_split` | `J0` / `J` / `UJ` | 2/2 | 0.050 / 0.049 / 0.049 | 0.060 / 0.061 / 0.061 | 0.421 | 0.611 / 0.612 / 0.612 | 0.484 / 0.485 / 0.484 | 290/127 | 91.22 / 92.85 / 103.31 | [J](../runs/ma_eval/euroc_v1_split/J/0) |
| `vio11_cross_device` | `R (!fail)` | 2/2 | 0.299 | 0.349 | 0.159 | 0.768 | 0.999 | 208/402 | 52.89 | [dir](../runs/ma_eval/vio11_cross_device/R/0) |
| `vio11_cross_device` | `A0 (!fail)` | 2/2 | 1.350 | 1.347 | 0.213 | 0.671 | 0.947 | 208/402 | 32.67 | [dir](../runs/ma_eval/vio11_cross_device/A0/0) |
| `vio11_cross_device` | `A1` | 2/2 | 0.266 | 0.293 | 0.165 | 0.767 | 1.000 | 71/539 | 20.44 | [dir](../runs/ma_eval/vio11_cross_device/A1/0) |
| `vio11_cross_device` | `A2` | 2/2 | 0.233 | 0.247 | 0.168 | 0.768 | 0.999 | 176/434 | 27.43 | [dir](../runs/ma_eval/vio11_cross_device/A2/0) |
| `vio11_cross_device` | `A3` | 2/2 | 0.236 | 0.249 | 0.171 | 0.765 | 0.999 | 311/546 | 56.47 | [dir](../runs/ma_eval/vio11_cross_device/A3/0) |
| `vio11_cross_device` | `G5` / `G7` | 2/2 | 0.237 / 0.241 | 0.251 / 0.252 | 0.171 / 0.171 | 0.764 / 0.759 | 0.999 / 0.999 | 311/545 / 310/543 | 49.47 / 48.90 | [G7](../runs/ma_eval/vio11_cross_device/G7/0) |
| `vio11_cross_device` | `D1` / `D2` / `D3` | 2/2 | 0.236 | 0.249 | 0.177 / 0.179 / 0.179 | 0.773 / 0.770 / 0.769 | 0.998 / 0.997 / 0.997 | 311/546 | 99.67 / 145.50 / 49.74 | [D2](../runs/ma_eval/vio11_cross_device/D2/0) |
| `vio11_cross_device` | `U` | 2/2 | 0.257 | 0.267 | 0.171 | 0.765 | 0.999 | 311/546 | 81.77 | [dir](../runs/ma_eval/vio11_cross_device/U/0) |
| `vio11_cross_device` | `J0` / `J` / `UJ` | 2/2 | 0.236 / 0.236 / 0.256 | 0.249 / 0.248 / 0.265 | 0.177 | 0.759 | 0.999 / 0.999 / 0.998 | 311/546 | 97.51 / 108.56 / 140.96 | [J](../runs/ma_eval/vio11_cross_device/J/0) |
| `vio11_4agent` | `R (!fail)` | 4/4 | 0.495 | 0.738 | 0.158 | 0.742 | 0.996 | 371/1749 | 74.86 | [dir](../runs/ma_eval/vio11_4agent/R/0) |
| `vio11_4agent` | `A0 (!fail)` | 2/4 | 5.299 | 6.914 | 0.277 | 0.587 | 0.877 | 371/1749 | 39.34 | [dir](../runs/ma_eval/vio11_4agent/A0/0) |
| `vio11_4agent` | `A1` | 4/4 | 0.258 | 0.314 | 0.162 | 0.767 | 0.999 | 197/1923 | 27.54 | [dir](../runs/ma_eval/vio11_4agent/A1/0) |
| `vio11_4agent` | `A2` | 4/4 | 0.241 | 0.293 | 0.167 | 0.763 | 0.999 | 297/1823 | 34.18 | [dir](../runs/ma_eval/vio11_4agent/A2/0) |
| `vio11_4agent` | `A3` | 4/4 | 0.229 | 0.273 | 0.166 | 0.764 | 1.000 | 491/2290 | 79.00 | [dir](../runs/ma_eval/vio11_4agent/A3/0) |
| `vio11_4agent` | `G5` / `G7` | 4/4 | 0.221 / 0.226 | 0.267 / 0.270 | 0.169 / 0.166 | 0.760 / 0.759 | 1.000 / 0.999 | 490/2289 / 489/2292 | 49.29 / 50.43 | [G7](../runs/ma_eval/vio11_4agent/G7/0) |
| `vio11_4agent` | `D1` / `D2` / `D3` | 4/4 | 0.229 | 0.273 | 0.172 / 0.175 / 0.175 | 0.775 / 0.772 / 0.772 | 0.999 / 0.998 / 0.998 | 491/2290 | 107.36 / 178.45 / 66.48 | [D2](../runs/ma_eval/vio11_4agent/D2/0) |
| `vio11_4agent` | `U` | 4/4 | 0.237 | 0.282 | 0.167 | 0.765 | 1.000 | 490/2291 | 73.77 | [dir](../runs/ma_eval/vio11_4agent/U/0) |
| `vio11_4agent` | `J0` / `J` / `UJ` | 4/4 | 0.229 / 0.229 / 0.238 | 0.273 / 0.275 / 0.284 | 0.171 / 0.171 / 0.172 | 0.765 / 0.765 / 0.766 | 0.999 | 491/2290 (UJ 490/2291) | 117.97 / 137.96 / 144.74 | [J](../runs/ma_eval/vio11_4agent/J/0) |

### 5.3 Held-Out TEST Split Positive Results (4 Cases × 14 Fusion Variants)

| Case | Variant | Reg | Joint ATE (m) | Cross ATE (m) | Chamfer (m) | F1@20cm | Cov@20cm | Acc/Rej | Time (s) | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vio01_cross_device` | `R (!fail)` | 2/2 | 0.583 | 1.381 | 0.139 | 0.730 | 0.935 | 50/320 | 36.30 | [dir](../runs/ma_eval/vio01_cross_device/R/0) |
| `vio01_cross_device` | `A0 (!fail)` | 2/2 | 0.689 | 0.993 | 0.191 | 0.646 | 0.730 | 50/320 | 19.94 | [dir](../runs/ma_eval/vio01_cross_device/A0/0) |
| `vio01_cross_device` | `A1` | **1/2** | 1.029 | 3.157 | 0.178 | 0.674 | 0.888 | 15/355 | 18.42 | [dir](../runs/ma_eval/vio01_cross_device/A1/0) |
| `vio01_cross_device` | `A2` | **2/2** | 0.685 | 0.961 | 0.192 | 0.649 | 0.733 | 39/331 | 17.05 | [dir](../runs/ma_eval/vio01_cross_device/A2/0) |
| `vio01_cross_device` | `A3` | 2/2 | 0.674 | 0.950 | 0.183 | 0.659 | 0.740 | 80/520 | 29.28 | [dir](../runs/ma_eval/vio01_cross_device/A3/0) |
| `vio01_cross_device` | `G5` / `G7` | 2/2 | 0.676 / 0.672 | 0.972 / 0.933 | 0.183 / 0.183 | 0.660 / 0.659 | 0.740 / 0.741 | 79/517 / 78/520 | 22.17 / 22.04 | [G7](../runs/ma_eval/vio01_cross_device/G7/0) |
| `vio01_cross_device` | `D1` / `D2` / `D3` | 2/2 | 0.674 | 0.950 | 0.179 / 0.183 / 0.183 | 0.683 / 0.676 / 0.677 | 0.697 / 0.698 / 0.698 | 80/520 | 62.18 / 85.93 / 24.03 | [D2](../runs/ma_eval/vio01_cross_device/D2/0) |
| `vio01_cross_device` | `U` | 2/2 | 0.675 | 0.949 | 0.183 | 0.660 | 0.739 | 80/517 | 25.71 | [dir](../runs/ma_eval/vio01_cross_device/U/0) |
| `vio01_cross_device` | `J0` / `J` / `UJ` | 2/2 | 0.674 / **0.632** / **0.635** | 0.950 / **0.852** / **0.856** | 0.184 / **0.166** / **0.167** | 0.668 / **0.685** / **0.683** | 0.713 / 0.741 / 0.740 | 80/520 (UJ 80/517) | 62.28 / 74.28 / 72.90 | [J](../runs/ma_eval/vio01_cross_device/J/0) |
| `vio03_vio04` | `R (!fail)` | 2/2 | 0.969 | 0.955 | 0.214 | 0.666 | 0.866 | 68/587 | 74.00 | [dir](../runs/ma_eval/vio03_vio04/R/0) |
| `vio03_vio04` | `A0` | 2/2 | 0.904 | 0.780 | 0.243 | 0.665 | 0.815 | 68/587 | 31.11 | [dir](../runs/ma_eval/vio03_vio04/A0/0) |
| `vio03_vio04` | `A1` | 2/2 | 0.956 | 0.922 | 0.205 | 0.700 | 0.856 | 16/639 | 32.56 | [dir](../runs/ma_eval/vio03_vio04/A1/0) |
| `vio03_vio04` | `A2` | 2/2 | 0.901 | 0.777 | 0.242 | 0.665 | 0.815 | 62/593 | 33.70 | [dir](../runs/ma_eval/vio03_vio04/A2/0) |
| `vio03_vio04` | `A3` | 2/2 | 0.914 | 0.798 | 0.248 | 0.657 | 0.805 | 150/877 | 49.97 | [dir](../runs/ma_eval/vio03_vio04/A3/0) |
| `vio03_vio04` | `G5` / `G7` | 2/2 | 0.924 / 0.914 | 0.813 / 0.800 | 0.251 / 0.250 | 0.648 / 0.655 | 0.798 / 0.804 | 150/875 / 150/879 | 43.29 / 43.32 | [G7](../runs/ma_eval/vio03_vio04/G7/0) |
| `vio03_vio04` | `D1` / `D2` / `D3` | 2/2 | 0.914 | 0.798 | 0.249 | 0.669 / 0.670 / 0.670 | 0.799 / 0.801 / 0.801 | 150/877 | 99.19 / 145.36 / 43.46 | [D2](../runs/ma_eval/vio03_vio04/D2/0) |
| `vio03_vio04` | `U` | 2/2 | 0.914 | 0.798 | 0.248 | 0.657 | 0.805 | 149/878 | 46.31 | [dir](../runs/ma_eval/vio03_vio04/U/0) |
| `vio03_vio04` | `J0` / `J` / `UJ` | 2/2 | 0.914 / 0.909 / 0.908 | 0.798 / 0.785 / 0.785 | 0.251 / 0.252 / 0.252 | 0.663 / 0.667 / 0.667 | 0.801 / 0.802 / 0.802 | 150/877 (UJ 149/878) | 92.18 / 107.03 / 108.95 | [J](../runs/ma_eval/vio03_vio04/J/0) |
| `vio13_cross_device` | `R (!fail)` | **1/2** | 1.607 | 2.250 | 0.292 | 0.478 | 0.809 | 137/728 | 103.16 | [dir](../runs/ma_eval/vio13_cross_device/R/0) |
| `vio13_cross_device` | `A0` | 2/2 | 0.516 | 0.560 | 0.174 | 0.666 | 0.931 | 137/728 | 40.86 | [dir](../runs/ma_eval/vio13_cross_device/A0/0) |
| `vio13_cross_device` | `A1` | 2/2 | 1.175 | 1.322 | 0.238 | 0.522 | 0.880 | 24/841 | 37.83 | [dir](../runs/ma_eval/vio13_cross_device/A1/0) |
| `vio13_cross_device` | `A2` | 2/2 | 0.914 | 1.175 | 0.202 | 0.598 | 0.866 | 73/792 | 33.38 | [dir](../runs/ma_eval/vio13_cross_device/A2/0) |
| `vio13_cross_device` | `A3` | 2/2 | **0.509** | **0.540** | 0.178 | 0.657 | 0.916 | 252/1094 | 81.85 | [dir](../runs/ma_eval/vio13_cross_device/A3/0) |
| `vio13_cross_device` | `G5` / `G7` | 2/2 | 0.510 / 0.511 | 0.540 / 0.541 | 0.179 / 0.179 | 0.654 / 0.652 | 0.915 / 0.916 | 253/1093 / 251/1097 | 72.10 / 73.01 | [G7](../runs/ma_eval/vio13_cross_device/G7/0) |
| `vio13_cross_device` | `D1` / `D2` / `D3` | 2/2 | 0.509 | 0.540 | **0.171** | 0.665 / **0.677** / **0.677** | 0.882 / 0.870 / 0.870 | 252/1094 | 143.48 / 191.08 / 70.29 | [D2](../runs/ma_eval/vio13_cross_device/D2/0) |
| `vio13_cross_device` | `U` | 2/2 | 0.511 | 0.544 | 0.178 | 0.657 | 0.916 | 251/1084 | 81.96 | [dir](../runs/ma_eval/vio13_cross_device/U/0) |
| `vio13_cross_device` | `J0` / `J` / `UJ` | 2/2 | 0.509 / 0.513 / 0.513 | 0.540 / 0.539 / 0.542 | 0.180 / 0.179 / 0.179 | 0.650 / 0.652 / 0.652 | 0.889 / 0.890 / 0.897 | 252/1094 (UJ 251/1084) | 131.72 / 150.88 / 159.64 | [J](../runs/ma_eval/vio13_cross_device/J/0) |
| `vio13_3agent` | `R (!fail)` | **1/3** | 1.442 | 2.698 | 0.259 | 0.517 | 0.854 | 142/1188 | 101.22 | [dir](../runs/ma_eval/vio13_3agent/R/0) |
| `vio13_3agent` | `A0 (!fail)` | 3/3 | 0.589 | 0.817 | 0.181 | 0.652 | 0.908 | 142/1188 | 43.23 | [dir](../runs/ma_eval/vio13_3agent/A0/0) |
| `vio13_3agent` | `A1` | 3/3 | 1.006 | 1.691 | 0.223 | 0.540 | 0.872 | 38/1292 | 38.24 | [dir](../runs/ma_eval/vio13_3agent/A1/0) |
| `vio13_3agent` | `A2` | 3/3 | 0.943 | 1.264 | 0.198 | 0.612 | 0.878 | 80/1250 | 40.18 | [dir](../runs/ma_eval/vio13_3agent/A2/0) |
| `vio13_3agent` | `A3` | 3/3 | **0.507** | **0.663** | 0.177 | 0.660 | 0.913 | 252/1633 | 77.60 | [dir](../runs/ma_eval/vio13_3agent/A3/0) |
| `vio13_3agent` | `G5` / `G7` | 3/3 | 0.506 / 0.509 | 0.670 / 0.657 | 0.179 / 0.179 | 0.659 / 0.656 | 0.913 / 0.913 | 254/1629 / 252/1632 | 66.22 / 66.59 | [G7](../runs/ma_eval/vio13_3agent/G7/0) |
| `vio13_3agent` | `D1` / `D2` / `D3` | 3/3 | 0.507 | 0.663 | **0.171** | 0.666 / **0.678** / **0.678** | 0.881 / 0.871 / 0.871 | 252/1633 | 134.40 / 194.65 / 66.75 | [D2](../runs/ma_eval/vio13_3agent/D2/0) |
| `vio13_3agent` | `U` | 3/3 | 0.506 | 0.658 | 0.179 | 0.658 | 0.911 | 257/1595 | 73.02 | [dir](../runs/ma_eval/vio13_3agent/U/0) |
| `vio13_3agent` | `J0` / `J` / `UJ` | 3/3 | 0.507 / 0.513 / 0.511 | 0.663 / 0.690 / 0.682 | 0.179 / 0.179 / 0.181 | 0.651 / 0.651 / 0.647 | 0.886 / 0.884 / 0.884 | 252/1633 (UJ 257/1595) | 126.94 / 145.46 / 147.64 | [J](../runs/ma_eval/vio13_3agent/J/0) |

### 5.4 Negative Sessions (`0%` False Merge Across All 14 Fusion Variants)

On all three true disjoint negative scenarios, every single fusion variant (`R` through `UJ`, `42` runs total) refused all cross-agent candidates cleanly:

| Case ID | Split | Disjoint Recordings | Connected | `false_merge_session` | GT Loop `FP / TN` | Ref-Agent ATE (non-P3) | P3 (`J`, `UJ`) Objective & Single-Agent Shift |
|---|---|---|---:|---|---|---:|---|
| `neg_v1_beerlab` | dev | `V1_01_easy` + `rosbag_beerlab_test` | 1/2 | **`False` (0/14)** | **`0 / 460`** | `0.0413 m` (`R` `0.0415`) | `230.5 -> 206.3`, `dp_max = 0.0732 m`, ATE -> `0.0505 m` |
| `neg_v2_vio11` | dev | `V2_01_easy` + `vio11` (`samsung`) | 1/2 | **`False` (0/14)** | **`0 / 350`** | `0.0660 m` | `520.5 -> 292.6`, `dp_max = 0.1798 m`, ATE -> `0.0599 m` |
| `neg_vio01_vio13` | test | `vio01` (`iphone`) + `vio13` (`samsung`) | 1/2 | **`False` (0/14)** | **`0 / 370`** | `0.8802 m` | `1688.9 -> 666.4`, `dp_max = 5.5775 m`, ATE -> `0.8764 m` |

- **Negative scoring note**: Because only 1 agent registers, `cross_ate` is `null` (`N/A`) and `neg_v2_vio11` / `neg_vio01_vio13` single-agent maps are scored against the session's merged GT reference PLY (resulting in large completeness errors from the unmerged second room/scene). Negative surface metrics are therefore excluded from positive multi-agent surface aggregates.
- **P3 single-agent limitation**: Even when zero cross-agent loops exist (`connected = 1/2`), P3 (`J`, `UJ`) still runs intra-agent depth-projection residuals across submaps of the sole reference agent, slightly perturbing `neg_v1_beerlab` (`+0.0092 m` ATE) and moving noisy local submaps up to `dp_max = 5.5775 m` on `neg_vio01_vio13` without altering `false_merge = False`.

### 5.5 Gravity-Prior & DoF Ablation (`G5` / `G7` vs `A3`, Positive Cases)

| Variant | Joint ATE Δ vs `A3` (mean / range) | Cross ATE Δ vs `A3` (mean / range) | Chamfer Δ vs `A3` (mean) | F1@20cm Δ vs `A3` (mean) | Runtime Δ vs `A3` |
|---|---|---|---|---|---|
| `G5` (`dof=5`, `gravity=0°`) | `+0.0008 m` (`-0.0072..+0.0092`) | `+0.0056 m` (`-0.0063..+0.0214`) | `+0.0011 m` (`-0.0003..+0.0029`) | `-0.0024` (`-0.0091..+0.0008`) | `-10.37 s` |
| `G7` (`dof=7`, `gravity=0°`) | `+0.0002 m` (`-0.0028..+0.0044`) | `-0.0026 m` (`-0.0174..+0.0029`) | `+0.0004 m` (`-0.0010..+0.0019`) | `-0.0029` (`-0.0062..+0.0005`) | `-10.11 s` |

Removing the 2° gravity prior slightly reduces F1@20cm (`-0.0024` / `-0.0029`) and speeds up solver/Stage-2 factor evaluation by `~10.1–10.4 s`, with mixed sub-centimeter ATE shifts across scenes.

---

## 6. Internal Mechanism Diagnostics (Positive Cases)

| Case | `A3` Stage-2 `(cand / disc / recl / pruned)` | `D1` vs `D2` Revisit `(intra / inter)` | `U` PCM `(chk / pass / maha / cap / proxy% / d2 p50 / p95 / lim?)` | `J` (`σ_d=0.15`) `(cost 0 -> f / dp_max / \|c\| med / it / fb?)` |
|---|---|---|---|---|
| `euroc_room1` | `219 / 132 / 4 / 0` | `42248/0` vs `42248/30380` | `24090 / 24057 / 33 / 0 / 98.16% / 0.81 / 5.00 / No` | `397.8 -> 374.8 / 0.023m, 0.38° / 0.0044 / 3 / No` |
| `euroc_v1_split` | `146 / 106 / 9 / 1` | `24755/0` vs `24755/23642` | `17766 / 16915 / 433 / 418 / 98.97% / 1.36 / 15.12 / No` | `466.8 -> 338.5 / 0.035m, 0.56° / 0.0062 / 3 / No` |
| `vio11_cross_device` | `257 / 129 / 6 / 0` | `17483/0` vs `17483/20092` | `21528 / 17194 / 458 / 3876 / 99.71% / 1.00 / 10.25 / No` | `859.1 -> 765.4 / 0.015m, 0.21° / 0.0048 / 3 / No` |
| `vio11_4agent` | `673 / 186 / 8 / 0` | `15682/0` vs `15682/30277` | `14488 / 10983 / 451 / 3054 / 99.18% / 0.73 / 11.28 / No` | `1059.2 -> 891.2 / 0.017m, 0.18° / 0.0042 / 3 / No` |
| `vio01_cross_device` | `239 / 32 / 9 / 0` | `17661/0` vs `17661/15367` | `1225 / 1111 / 31 / 83 / 99.39% / 4.47 / 14.86 / No` | `2304.5 -> 1425.5 / 0.732m, 7.72° / 0.0174 / 3 / No` |
| `vio03_vio04` | `378 / 82 / 6 / 0` | `17978/0` vs `17978/16612` | `2278 / 2245 / 15 / 18 / 99.33% / 1.08 / 6.86 / No` | `1083.6 -> 900.4 / 0.598m, 1.50° / 0.0078 / 3 / No` |
| `vio13_cross_device` | `543 / 119 / 60 / 0` | `16953/0` vs `16953/19545` | `9316 / 7108 / 301 / 1907 / 99.67% / 4.65 / 17.36 / No` | `2939.5 -> 2034.0 / 0.479m, 0.94° / 0.0083 / 3 / No` |
| `vio13_3agent` | `613 / 116 / 56 / 0` | `17079/0` vs `17079/20316` | `5140 / 4110 / 291 / 739 / 99.47% / 1.22 / 4.18 / No` | `2850.1 -> 1938.6 / 0.400m, 0.86° / 0.0077 / 3 / No` |

---

## 7. Paired Comparisons (All 8 Pairs Across 8 Positive Cases)

Full per-pair, per-case numbers are stored in [../runs/ma_eval/comparisons.csv](../runs/ma_eval/comparisons.csv). For `A2–A1`, both the full `n=8` positive set and the `n=7` **`both_full_reg`** common-registration subset (excluding `vio01_cross_device`, where `A1` only registered `1/2` agents and `A2` recovered `2/2`) are reported separately. For all other pairs (`A3–A2` through `UJ–U`), `both_full_reg` is **`8/8` (`100%`)**.

| Pair | Joint ATE Δ (better <0) | Cross ATE Δ (better <0) | Chamfer Δ (better <0) | F1@20cm Δ (better >0) | Cov@20cm Δ (better >0) | Reg Δ / Full-Reg Rate | Loop Recall Δ (better >0) | Runtime Δ (s) |
|---|---|---|---|---|---|---|---|---|
| **`A2 - A1`** (`n=8`) | **`-0.0963 m`** (`7/8` wins) | **`-0.3726 m`** (`7/8` wins) | `-0.0003 m` (`3/8` wins) | **`+0.0106`** (`5/8` wins) | `-0.0257` (`3/8` wins) | `+0.125` (`8/8` vs `7/8`) | **`+0.3567`** (`8/8` wins) | `+1.60 s` (`2/8` faster) |
| **`A2 - A1`** (`both_full_reg`, `n=7`) | **`-0.0610 m`** (`6/7` wins) | **`-0.1122 m`** (`6/7` wins) | **`-0.0023 m`** (`3/7` wins) | **`+0.0156`** (`5/7` wins) | `-0.0072` (`3/7` wins) | `both 100%` (`n=7`) | **`+0.3377`** (`7/7` wins) | `+2.02 s` (`1/7` faster) |
| **`A3 - A2`** (`both_full_reg=8/8`) | **`-0.1062 m`** (`6/8` wins) | **`-0.1557 m`** (`6/8` wins) | **`-0.0058 m`** (`6/8` wins) | **`+0.0139`** (`6/8` wins) | **`+0.0105`** (`6/8` wins) | `+0.000` (`8/8` both) | **`+0.1405`** (`8/8` wins) | `+35.43 s` (`0/8` faster) |
| **`D2 - D1`** (`both_full_reg=8/8`) | `0.0000 m` (0/8) | `0.0000 m` (0/8) | `+0.0008 m` (`4/8` wins) | `+0.0019` (`4/8` wins) | `-0.0022` (`4/8` wins) | `0` (`8/8` both) | `0.0000` (identical) | `+44.01 s` (`0/8` faster) |
| **`D2 - D3`** (`both_full_reg=8/8`) | `0.0000 m` (0/8) | `0.0000 m` (0/8) | `+0.0000 m` (`2/8` wins) | `+0.0000` (`5/8` wins) | `-0.0000` (`2/8` wins) | `0` (`8/8` both) | `0.0000` (identical) | `+92.54 s` (`D3` cache hit) |
| **`U - A3`** (`both_full_reg=8/8`) | `+0.0037 m` (`3/8` wins) | `+0.0031 m` (`5/8` wins) | `+0.0001 m` (`4/8` wins) | `-0.0001` (`5/8` wins) | `-0.0004` (`0/8` wins) | `0` (`8/8` both) | `+0.0001` (`1/8` wins) | `+2.87 s` (`4/8` faster) |
| **`J - D2`** (`both_full_reg=8/8`) | **`-0.0047 m`** (`4/8` wins) | **`-0.0106 m`** (`5/8` wins) | `+0.0004 m` (`3/8` wins) | `-0.0097` (`2/8` wins) | **`+0.0086`** (`7/8` wins) | `0` (`8/8` both) | `0.0000` (same `A3` loops) | **`-32.13 s`** (`8/8` faster) |
| **`J - J0`** (`both_full_reg=8/8`) | **`-0.0047 m`** (`4/8` wins) | **`-0.0106 m`** (`5/8` wins) | **`-0.0024 m`** (`5/8` wins) | **`+0.0030`** (`7/8` wins) | **`+0.0036`** (`6/8` wins) | `0` (`8/8` both) | `0.0000` (same `A3` loops) | `+8.68 s` (`1/8` faster) |
| **`UJ - U`** (`both_full_reg=8/8`) | **`-0.0047 m`** (`4/8` wins) | **`-0.0105 m`** (`5/8` wins) | `-0.0003 m` (`3/8` wins) | `+0.0020` (`4/8` wins) | `-0.0061` (`2/8` wins) | `0` (`8/8` both) | `0.0000` (same `U` loops) | `+59.25 s` (`0/8` faster) |

---

## 8. Hypothesis Verdicts (H1–H4)

### H1 — Drift-adaptive PCM (`A2–A1`) & Stage-2 Refinement (`A3–A2`) -> **được hỗ trợ**

- **Evidence**: [comparisons.csv](../runs/ma_eval/comparisons.csv), [summary.csv](../runs/ma_eval/summary.csv).
  - Switching from fixed thresholds (`A1`) to drift-adaptive loop cycles (`A2`) raises full agent registration from `7/8` to **`8/8`** (recovering `vio01_cross_device` `1/2 -> 2/2` and cutting its Cross ATE from `3.157 m -> 0.961 m`), improves `loop_recall_cand` on **`8/8`** cases (`+0.3567` all / `+0.3377` common `n=7`), and improves Joint ATE on `7/8` cases (`-0.0963 m` all / `6/7, -0.0610 m` common) and F1@20cm on `5/8` (`+0.0106` / `+0.0156`). Note: `loop_precision` stays high (`0.973–1.000` on `A2` vs `0.938–1.000` on `A1`, losing `0.025` only on `vio13_3agent`).
  - Adding Stage-2 pose-guided discovery, loop reclamation, and post-solve pruning (`A3–A2`) rescues **`1,094` newly discovered + `150` reclaimed** loops (`1` pruned edge on `euroc_v1_split`), lifts `loop_recall_cand` on **`8/8`** cases (`+0.1405`, reaching `0.925–1.000`), and improves Joint ATE (`6/8`, `-0.1062 m`, cutting `vio13_cross_device` `0.914 -> 0.509 m` and `vio13_3agent` `0.943 -> 0.507 m`), Cross ATE (`6/8`, `-0.1557 m`), Chamfer (`6/8`, `-0.0058 m`), F1@20cm (`6/8`, `+0.0139`), and Coverage@20cm (`6/8`, `+0.0105`), with **`0` false merges across all negative runs**.
- **Limitations**: Stage-2 adds `+35.43 s` mean runtime (`8/8` slower). Without pruning-disabled vs pruning-enabled sub-ablations, Stage-2's gain combines discovery (`1,094` edges), reclamation (`150` edges), and minimal pruning (`1` edge total).

### H2 — Cross-Agent Revisit Depth Agreement (`D2–D1`, `D2–D3`) -> **kết quả trái chiều**

- **Evidence**: [comparisons.csv](../runs/ma_eval/comparisons.csv), [euroc_room1 D2](../runs/ma_eval/euroc_room1/D2/0), [vio13_cross_device D2](../runs/ma_eval/vio13_cross_device/D2/0).
  - Adding `15,367–30,380` cross-agent depth pairs (`D2`) on top of intra-agent revisit (`D1`) leaves agent registration and poses identical to `A3` (`0.0000 m` ATE delta). Surface results split cleanly by scene geometry: `D2` improves F1@20cm on `4/8` cases (`vio13_cross_device +0.0128`, `vio13_3agent +0.0117`, `euroc_v1_split +0.0038`, `vio03_vio04 +0.0004`; mean `+0.0019`) and Chamfer on `4/8` cases (`euroc_v1_split -0.0015 m`, `euroc_room1 -0.0007 m`, `vio13_3agent -0.0001 m`, `vio13_cross_device -0.0000 m`), while regressing on `vio01` (`F1 -0.0068`, `Chamfer +0.0035 m`) and `vio11` (`F1 -0.0031/-0.0032`, `Chamfer +0.0019/+0.0028 m`, overall mean Chamfer `+0.0008 m`, Cov@20cm `-0.0022`).
  - Confidence-weighted vs unweighted voxel fusion (`D2–D3`) changes surface metrics negligibly (`mean Δ Chamfer = +0.0000 m`, `mean Δ F1@20cm = +0.0000`, `max |Δ F1| = 0.0003`).
- **Limitations**: Cross-agent revisit adds `+44.01 s` mean runtime over `D1`. When residual pose/calibration misalignment (`~0.24–0.95 m` on Phone Rig) shifts reprojected depths across camera viewpoints, cross-agent median clamping can prune valid geometry or slightly blur surfaces (`vio01` Cov/F1 drops vs `A3` `0.740 -> 0.698`), whereas fixed-rig `euroc` / well-aligned `vio13` benefit on F1@20cm.

### H3 — Uncertainty-Aware Mahalanobis PCM (`U–A3`) -> **kết quả trái chiều**

- **Evidence**: [comparisons.csv](../runs/ma_eval/comparisons.csv), [vio11_cross_device U](../runs/ma_eval/vio11_cross_device/U/0), [vio13_3agent U](../runs/ma_eval/vio13_3agent/U/0).
  - Using frozen `chi2_threshold = 18.475` (`df=7, p=0.99`), `U` preserves `8/8` full registration, `0/3` false merges, and `100%` finite deterministic solves (`0` clique step-limit hits). Non-ref Cross ATE improves slightly on `5/8` cases (`vio13_3agent -0.0046 m`, `vio01 -0.0014 m`), and F1@20cm improves on `5/8` (`-0.0001` mean). However, `U` rejects slightly differently on `vio11` (`1` extra rejection in `vio11_4agent` Stage-2), causing Joint/Cross ATE regressions on `vio11_cross_device` (`+0.0205 m / +0.0176 m`) and `vio11_4agent` (`+0.0086 m / +0.0090 m`), shifting overall mean Joint ATE by `+0.0037 m` and Cross ATE by `+0.0031 m` with virtually identical loop precision/recall (`+0.0000 / +0.0001`).
- **Limitations**: **`98.16%–99.71%` of pair checks fell back to the parametric SPD proxy covariance**, because the prebuilt artifact bundles omit native `7x7` OpenVINS/local-graph covariances. Consequently, this experiment falsifies superiority of the *proxy-based* Mahalanobis gate over well-tuned drift-adaptive PCM, while leaving measured-covariance `U` untested on real data.

### H4 — Joint Pose & Depth Optimization (`J–D2`, `J–J0`, `UJ–U`) -> **kết quả trái chiều**

- **Evidence**: [comparisons.csv](../runs/ma_eval/comparisons.csv), [vio01_cross_device J](../runs/ma_eval/vio01_cross_device/J/0), [vio13_cross_device J](../runs/ma_eval/vio13_cross_device/J/0).
  - **Versus `D2` (`J–D2`)**: All `8/8` positive cases and `3/3` negative cases decreased the joint objective monotonically with **`0` fallbacks**. On challenging cross-device `vio01`, `J` delivers substantial across-the-board gains (**Joint ATE `0.674 -> 0.632 m` (`-0.0418 m`)**, **Cross ATE `0.950 -> 0.852 m` (`-0.0981 m`)**, **Chamfer `0.183 -> 0.166 m` (`-0.0163 m`)**, **F1@20cm `0.676 -> 0.685` (`+0.0088`)**, **Cov@20cm `0.698 -> 0.741`**), and across all `8` cases improves Cross ATE `5/8` (`-0.0106 m`), Joint ATE `4/8` (`-0.0047 m`), Coverage@20cm `7/8` (`+0.0086`), while running **`-32.13 s` faster** (`8/8`). However, `J` trails `D2` on F1@20cm (`6/8` losses, mean `-0.0097`, e.g., `vio13_* -0.0254 / -0.0266`, `euroc_v1_split -0.0173`) and Chamfer (`5/8` losses, mean `+0.0004 m`), because `J` optimizes per-image scalar log-depth corrections over a `2,000`-pair sampled budget without `D2`'s dense per-pixel clamping/rejection across all `32k–72k` overlap pairs.
  - **Versus locked-pose `J0` (`J–J0`)**: Isolating pose optimization under the exact same P3 depth objective and pair budget clearly validates joint pose+depth coupling: unlocking poses improves **F1@20cm in `7/8` cases (`+0.0030`)**, Coverage@20cm in `6/8` (`+0.0036`), Chamfer in `5/8` (`-0.0024 m`, `vio01 -0.0182 m`), Cross ATE `5/8` (`-0.0106 m`), and Joint ATE `4/8` (`-0.0047 m`), at `+8.68 s` optimization cost.
  - **Interaction with `U` (`UJ–U`)**: Adding P3 on top of `U` mirrors `J–A3` (`-0.0047 m` Joint ATE `4/8`, `-0.0105 m` Cross ATE `5/8`, `-0.0003 m` Chamfer `3/8`, `+0.0020` F1@20cm `4/8`, `+59.25 s`), showing near-additive behavior with `vio01` improving `-0.0932 m` Cross ATE and `+0.0237` F1@20cm.
- **Limitations**: Fixed `joint_sigma_d = 0.15` (calibrated on DEV) avoids cost divergence, yet scalar per-image depth multipliers cannot suppress local noisy pixels like dense `D2` filtering, and in single-agent negative sessions (`neg_*`), intra-agent depth pairs can slightly shift the single registered trajectory (`dp_max = 5.58 m` on noisy `neg_vio01_vio13`).

---

## 9. Runtime, Peak RAM/VRAM, Cache Audit & Online ROS 2 Status

### 9.1 Per-Step Timing Breakdown & Memory (Warm Cache, 8 Positive Cases)

| Variant | Mean Load | Mean Desc | Mean Reg | Mean Solve | Mean Stage-2 | Mean Revisit | Mean JointRef | Mean Voxel+Write | Mean Score | **Mean Total (min–max)** | Peak RAM (MB) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1` | 1.32 | 0.64 | 0.80 | 5.68 | 0.00 | 0.00 | 0.00 | ~9.5 | 8.03 | **25.98 s** (`14.64–38.24`) | 10,560.4 | 18.4 |
| `A2` | 1.35 | 0.65 | 0.77 | 7.90 | 0.00 | 0.00 | 0.00 | ~9.3 | 7.59 | **27.58 s** (`15.34–40.18`) | 10,560.4 | 18.4 |
| `A3` | 1.33 | 0.62 | 0.79 | 7.90 | 35.79 | 0.00 | 0.00 | ~9.2 | 7.34 | **63.01 s** (`29.28–81.85`) | 10,560.4 | 99.8 |
| `G5` / `G7` | ~1.3 | ~0.6 | ~0.8 | ~4–5 | ~28 | 0.00 | 0.00 | ~9.0 | ~7.0 | **52.64 / 52.90 s** (`22.0–73.0`) | 10,560.4 | 81.1 / 83.5 |
| `D1` | 1.34 | 0.62 | 0.79 | 7.85 | 28.90 | 48.69 | 0.00 | ~8.6 | 6.89 | **103.71 s** (`62.18–143.48`) | 10,560.4 | 402.6 |
| `D2` | 1.42 | 0.65 | 0.76 | 7.92 | 29.05 | 92.65 | 0.00 | ~8.6 | 6.73 | **147.72 s** (`85.93–194.65`) | 10,560.4 | 402.0 |
| `D3` (cache hit) | 1.30 | 0.61 | 0.81 | 7.98 | 29.13 | 0.00 | 0.00 | ~8.6 | 6.76 | **55.18 s** (`24.03–70.29`) | 10,560.4 | 18.4 |
| `U` | 1.28 | 0.60 | 7.69 | 8.61 | 31.20 | 0.00 | 0.00 | ~9.3 | 7.26 | **65.89 s** (`25.71–81.96`) | 10,560.4 | 88.4 |
| `J0` | 1.32 | 0.60 | 2.23 | 7.93 | 30.21 | 0.00 | 46.12 | ~9.5 | 9.02 | **106.91 s** (`62.28–135.49`) | 10,560.4 | 396.5 |
| `J` | 1.33 | 0.67 | 0.79 | 7.96 | 29.17 | 0.00 | 59.04 | ~9.5 | 7.18 | **115.59 s** (`74.28–150.88`) | 10,560.4 | 396.5 |
| `UJ` | 1.38 | 0.65 | 7.79 | 8.72 | 31.57 | 0.00 | 58.35 | ~9.6 | 7.09 | **125.13 s** (`72.90–159.64`) | 10,560.4 | 396.5 |

### 9.2 Cold-Cache (`--no-caches`) vs Warm-Cache Verification (`euroc_room1`, Seed 0)

Verified in [../runs/ma_eval/cold_cache_check/summary.csv](../runs/ma_eval/cold_cache_check/summary.csv) vs `runs/ma_eval/euroc_room1/{A3,D2,U,J}/0/timings.json`:

| Variant | Mode | Cache State | Load (s) | Desc (s) | Reg (s) | Solve (s) | Stg2 (s) | Rev / JR (s) | Vox+Score (s) | **Total (s)** | RAM (MB) | VRAM (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A3` | **COLD (`--no-caches`)** | `cold` | 6.39 | 8.25 | 9.78 | 9.37 | 44.43 | 0.00 / 0.00 | 15.44 | **94.13 s** | 4,161.0 | 95.9 |
| `A3` | Warm (`ma_eval`) | `mixed` | 0.54 | 0.37 | 0.75 | 9.62 | 46.90 | 0.00 / 0.00 | 7.57 | **66.25 s** | 3,882.4 | 93.0 |
| `D2` | **COLD (`--no-caches`)** | `cold` | 5.71 | 7.63 | 9.91 | 9.32 | 44.19 | 69.23 / 0.00 | 7.44 | **153.91 s** | 4,161.0 | 179.8 |
| `D2` | Warm (`ma_eval`) | `mixed` | 0.56 | 0.34 | 0.62 | 9.79 | 41.63 | 76.34 / 0.00 | 7.76 | **137.55 s** | 3,882.4 | 178.0 |
| `U` | **COLD (`--no-caches`)** | `cold` | 5.69 | 7.68 | 24.61 | 9.05 | 44.01 | 0.00 / 0.00 | 7.29 | **98.80 s** | 4,161.0 | 95.9 |
| `U` | Warm (`ma_eval`) | `warm` | 0.56 | 0.36 | 16.06 | 9.42 | 40.89 | 0.00 / 0.00 | 7.85 | **75.67 s** | 3,882.4 | 18.4 |
| `J` | **COLD (`--no-caches`)** | `cold` | 5.67 | 7.61 | 9.79 | 9.22 | 44.01 | 0.00 / 42.70 | 7.12 | **126.74 s** | 4,161.0 | 169.6 |
| `J` | Warm (`ma_eval`) | `warm` | 0.58 | 0.39 | 0.79 | 9.94 | 42.80 | 0.00 / 44.96 | 7.71 | **107.70 s** | 4,186.5 | 169.6 |

Cold-cache runs faithfully incur `~5.7–6.4 s` HDF5/artifact loading, `~7.6–8.3 s` XFeat descriptor computation, and `~9.8–24.6 s` PnP+PCM registration instead of `< 1 s`, confirming zero hidden cross-run state leakage and identical accuracy metrics between cold and warm runs.

### 9.3 Online ROS 2 Status (`blocked / unverified`)

- **ROS 2 unit test regression**: **PASSED (`15 passed in 0.60 s`)** inside the ROS 2 Humble container environment (`ros2/accord_ros/test`).
- **Online multi-agent bag replay telemetry**: **`blocked / unverified`**. The workspace does not contain a live/replay multi-agent ROS 2 bag benchmark harness measuring `bytes/summary`, `summary-to-correction` p50/p95 latency, queue backlog, or dropped messages. Per contract, offline wall-clock timings are **not** extrapolated to online latency or bandwidth bounds.

---

## 10. Final Verification Checklist, Reproduction Commands & Deliverables

### 10.1 Contract Checklist Verification

- [x] **Existing + New Test Suites Re-run After Final Edits**:
  - `./accord test` (Docker CPU mode `ACCORD_GPUS=none`): **`281 passed, 1 skipped in 51.87 s`** (`1` skipped is the CUDA-only test; `0` failures).
  - GPU projection parity (`tests/test_gpu_projection_parity.py` on RTX 4060 CUDA): **`4 passed in 1.99 s`**.
  - ROS 2 test suite (`ros2/accord_ros/test`): **`15 passed in 0.60 s`**.
- [x] **Dual CPU Smoke Determinism + Tamper Rejection**: `30/30` identical registration decisions & constraint IDs across two independent `ma_smoke` runs (`max |diff| = 0.00e+00`); input byte modification triggered `run_signature mismatch` on `--resume`.
- [x] **8 Paired Comparisons Executed & Analyzed**: `A2–A1`, `A3–A2`, `D2–D1`, `D2–D3`, `U–A3`, `J–D2`, `J–J0`, and `UJ–U` exported in [../runs/ma_eval/comparisons.csv](../runs/ma_eval/comparisons.csv) with common-registration vs full-registration rates reported separately.
- [x] **H1–H4 Verdicts Assigned with Evidence & Limits**: `được hỗ trợ` (`H1`) and `kết quả trái chiều` (`H2`, `H3`, `H4`).
- [x] **Source Integrity, Git Hygiene & Diff Review**: `136/136` source checksums verified unchanged (`0` mismatches); `config/multi_agent/*.local.yaml`, `runs/`, datasets, weights, and large PLYs excluded from Git; no push/PR issued.

### 10.2 Exact Reproduction Commands

```bash
# 1. Core unit & integration tests (281 passed, 1 skipped on CPU container)
./accord test

# 2. CUDA projection parity test (RTX 4060 / CUDA enabled)
scripts/docker.sh pytest -v tests/test_gpu_projection_parity.py

# 3. ROS 2 regression tests (15 passed)
scripts/docker.sh bash -c 'export PYTHONPATH="/workspace/ros2/accord_ros:${PYTHONPATH}" && pytest -v ros2/accord_ros/test'

# 4. CPU synthetic fixture smoke benchmark (all 15 variants S..UJ)
python3 scripts/benchmark_multi_agent.py \
  --config tests/fixtures/multi_agent/benchmark.yaml --out runs/ma_smoke_p3 --dry-run
python3 scripts/benchmark_multi_agent.py \
  --config tests/fixtures/multi_agent/benchmark.yaml --out runs/ma_smoke_p3

# 5. Full real-data benchmark (seed 0, 11 cases x 15 variants = 165 runs)
scripts/docker.sh python3 scripts/benchmark_multi_agent.py \
  --config config/multi_agent/benchmark.local.yaml --out runs/ma_eval --resume

# 6. Cold-cache audit (euroc_room1, A3/D2/U/J, all caches bypassed)
scripts/docker.sh python3 scripts/benchmark_multi_agent.py \
  --config config/multi_agent/benchmark.local.yaml --out runs/ma_eval/cold_cache_check \
  --cases euroc_room1 --variants A3,D2,U,J --seeds 0 --no-caches
```

### 10.3 Changed & Added Repository Files

- **Modified tracked files (`11`)**:
  - `.gitignore` (ignores `config/multi_agent/*.local.yaml` and `runs/`)
  - `docs/MULTI_AGENT_MAPPING.md`
  - `scripts/fuse_session.py`, `scripts/score_session.py`
  - `src/accord/mapper/matching.py`, `src/accord/mapper/revisit.py`
  - `src/accord/multi_agent/{fusion,global_graph,pcm,registration,report}.py`
- **Added tracked deliverables**:
  - `config/multi_agent/benchmark.example.yaml`, `config/multi_agent/references/vio03_vio04.reference.yaml`
  - `scripts/benchmark_multi_agent.py`
  - `src/accord/multi_agent/joint_refinement.py`
  - `tests/fixtures/multi_agent/{benchmark.yaml,build_fixture.py,data/}` (`3.8 MB` CPU fixture)
  - `tests/test_{multi_agent_scorer_and_runner,uncertainty_pcm,joint_refinement,gpu_projection_parity}.py`
  - `docs/MULTI_AGENT_EXPERIMENTS.md` (this report)
- **Local / gitignored artifacts**:
  - `config/multi_agent/benchmark.local.yaml`
  - `runs/ma_eval/{p0_baseline/,summary.csv,comparisons.csv,report.md,cold_cache_check/,<case>/<variant>/0/}`
  - `runs/ma_smoke_p3/`
