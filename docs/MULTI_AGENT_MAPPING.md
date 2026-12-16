# Multi-agent mapping architecture and design contract

Status: Implemented (Phases 0–6)

This document defines the architecture, data contracts, and runtime pipelines for combining independent ACCORD runs into a single metric Sim(3) global map and trajectory set. It deliberately keeps the single-agent tracking and mapping pipeline untouched and supports both deterministic offline fusion and asynchronous online ROS 2 coordination over the same versioned artifacts.

## 0. System architecture and module map

```mermaid
flowchart TB
    subgraph S1["1. Edge Agents (Independent, Non-Blocking)"]
        A1["Agent 1 (Cam + IMU) -> OpenVINS + DA3 + Local Mapper"]
        A2["Agent N (Cam + IMU) -> OpenVINS + DA3 + Local Mapper"]
    end

    subgraph S2["2. Immutable Run Artifacts (artifacts.py & mapper.py)"]
        R1["manifest.json (SHA-256) + run.json + *.tum"]
        R2["map/map_index.json + map/graph.json + submaps/*.npz"]
    end

    subgraph S3["3. Multi-Agent Backend (src/accord/multi_agent/)"]
        L["session.py: Validate schema & checksums"]
        D["descriptors.py: 4-cell signed VLAD-lite global descriptors"]
        V["retrieval.py: Cross-agent Cosine Top-K candidates"]
        M["matching.py: XFeat + LighterGlue -> EPnP + Bidirectional Sim(3)"]
        P["pcm.py: Pairwise Consistency Max Clique (Outlier Rejection)"]
        G["global_graph.py: BFS Init + Connected Components + 5/7-DoF Solver"]
        RV["revisit.py: Multi-Resolution Cross-Agent Depth Agreement"]
        F["fusion.py & report.py: Namespaced Voxel Fusion + Quality Gates"]
    end

    subgraph S4["4. Outputs & Visualization"]
        O1["global_map.ply + global_map_index.json"]
        O2["global_trajectories/*.tum + agent_poses.json"]
        O3["constraints.json + report.json + manifest.json"]
        O4["Rerun Viewer (./accord view-session) & ROS 2 TF2"]
    end

    A1 --> R1
    A2 --> R2
    R1 --> L
    R2 --> L
    L --> D --> V --> M --> P --> G --> RV --> F
    L -->|"prior / intra-agent edges"| G
    F --> O1
    F --> O2
    F --> O3
    O1 --> O4
    O2 --> O4
    O3 --> O4
```

| Stage | Responsibility | Implementation |
|---|---|---|
| Artifact manifest & checksums | Atomic `manifest.json`, SHA-256 verification, ID validation | [artifacts.py](../src/accord/artifacts.py), [engine.py](../src/accord/engine.py) |
| Local graph export | Export `map/graph.json` (`odometry`, `points`, `scale` edges) | [mapper.py](../src/accord/mapper/mapper.py) |
| Session validation | Parse `accord.multi_agent` v1 YAML/JSON, support legacy runs | [session.py](../src/accord/multi_agent/session.py) |
| Shared geometric verifier | XFeat/LighterGlue PnP + 4x4 tile spread + bidirectional Sim(3) check | [matching.py](../src/accord/mapper/matching.py) |
| Descriptor & VPR retrieval | L2-normalized VLAD-lite / BoW pooling + cross-agent top-K retrieval | [descriptors.py](../src/accord/multi_agent/descriptors.py), [retrieval.py](../src/accord/multi_agent/retrieval.py) |
| Outlier rejection (PCM) | Pairwise Sim(3) consistency graph + Bron–Kerbosch max clique | [pcm.py](../src/accord/multi_agent/pcm.py), [registration.py](../src/accord/multi_agent/registration.py) |
| Global Sim(3) pose graph | Connected-component gauge isolation, BFS init, 5-DoF `Graph` / 7-DoF `Sim3Graph` | [graph.py](../src/accord/mapper/graph.py), [global_graph.py](../src/accord/multi_agent/global_graph.py) |
| Cross-agent fusion & gates | Frame ID namespacing, multi-res revisit, voxel fusion, `report.json` | [revisit.py](../src/accord/mapper/revisit.py), [fusion.py](../src/accord/multi_agent/fusion.py), [report.py](../src/accord/multi_agent/report.py) |
| CLIs & Rerun viewer | Offline fusion, sequence splitting, multi-agent 3D viewer | [fuse_session.py](../scripts/fuse_session.py), [run_split_multi_agent.py](../scripts/run_split_multi_agent.py), [view_session.py](../scripts/view_session.py) |
| Online ROS 2 coordination | Compact `SubmapSummary` / `AgentCorrection` protocol, `CoordinatorNode` | [protocol.py](../ros2/accord_ros/accord_ros/protocol.py), [coordinator.py](../ros2/accord_ros/accord_ros/coordinator.py), [node.py](../ros2/accord_ros/accord_ros/node.py) |

## 1. Scope and non-goals

### Scope

- Each agent has one camera and one IMU and runs the existing ACCORD pipeline
  independently.
- Each agent produces an immutable local run containing its local trajectory,
  submaps, and local graph results.
- A fusion job consumes two or more completed runs and produces a global map,
  global trajectories, inter-agent constraints, and a quality report.
- Inter-agent alignment is represented as Sim(3) unless a later solver explicitly
  proves that an SE(3) constraint is appropriate.

### Non-goals for the first implementation

- Peer-to-peer distributed optimization.
- Running several sensor streams through one `Engine` instance.
- Blocking local tracking on a network coordinator.
- Rewriting local submaps after global optimization.
- Treating ROS `PointCloud2` as the map interchange format.

## 2. Terminology and identifiers

| Term | Meaning |
|---|---|
| `session_id` | One multi-agent mapping session. |
| `agent_id` | Stable identifier of a robot/sensor rig within a session. |
| `run_id` | One execution of one agent. It is unique within the artifact store. |
| `submap_id` | Local submap identifier, unique within a run. |
| `global_submap_id` | Namespaced identifier: `<agent_id>/<submap_id>`. |
| local frame `A_i` | The odometry/world frame produced by agent `i`. |
| global frame `G` | The session map frame and graph gauge. |

Identifiers are opaque strings. They must not be derived from filesystem paths,
wall-clock timestamps, or array positions. A local legacy key such as `000123`
remains valid inside an existing run, while session artifacts use
`robot_01/000123` (and `<agent_id>/<frame_id>` inside voxel fusion) to prevent
collisions across synchronized clocks.

## 3. Coordinate and transform contract

ACCORD uses homogeneous matrices and right-handed coordinates. Lengths are
meters and timestamps are integer nanoseconds at the artifact boundary.

A serialized transform is named `T_parent_child` and maps coordinates from the
child frame into the parent frame:

```text
x_parent = T_parent_child * x_child
```

The global placement of a local submap is therefore:

```text
T_G_submap = T_G_Ai * T_Ai_submap
```

When placing a submap into `G`, internal camera baselines (`sm['poses'][:, :3, 3]`)
are scaled on an in-memory copy by `s_G / s_local`, while `world_points()` scales
the dense depth grid by `sim3.scale(T_G_submap)`. Source archives are never mutated.

### Gauge and Sim(3) frame relationship

```mermaid
flowchart LR
    subgraph G["Global Frame G (Fixed Gauge)"]
        REF["Reference Agent A1 (T_G_A1 = I)"]
        REG["Registered Agent A2 (T_G_A2: s*R, t)"]
        SUB["Submap robot_02/000015 (T_G_submap = T_G_A2 * T_A2_submap)"]
        REF <-->|"inter_agent Sim(3) or prior"| REG
        REG -->|"T_A2_submap"| SUB
    end

    subgraph UNREG["Disconnected Component"]
        A3["Agent A3 (No path to A1)"]
        U3["Reported as unregistered (excluded from global_map.ply)"]
        A3 --> U3
    end
```

The global graph has exactly one fixed gauge. By default, the first registered
agent's first accepted submap is fixed at identity:

```text
T_G_Areference = I
```

A session may select another reference agent, but it must record that choice in
the session manifest. An agent with no path to the fixed gauge is reported as
`unregistered`; it must not be silently placed into the global map.

A global agent placement is a similarity transform:

```text
x_G = s * R * x_Ai + t
```

The scale `s` must be finite and strictly positive. Rotation must be a proper
rotation (determinant close to +1). Source local archives remain unchanged;
scale and global transforms are applied while loading/fusing them.

Local live-pose correction is not the same object as `T_G_Ai`. In particular,
the existing mapper's `T_map_odom` correction is a pose correction for the live
stream and excludes the dense node scale. It must not be serialized as the full
global Sim(3) agent placement.

## 4. Versioned session manifest

A session manifest is the entry point for offline fusion. The minimum shape is:

```yaml
schema: accord.multi_agent
schema_version: 1
session_id: warehouse_01
reference_agent_id: robot_01
agents:
  - agent_id: robot_01
    run_id: run_20261201_001
    artifact: runs/robot_01
    coordinate_frame: odom_robot_01
    time_unit: ns
    length_unit: m
    handedness: right
  - agent_id: robot_02
    run_id: run_20261201_002
    artifact: runs/robot_02
    coordinate_frame: odom_robot_02
    time_unit: ns
    length_unit: m
    handedness: right
```

Required validation rules:

- `schema` must equal `accord.multi_agent`.
- `schema_version` must be supported by the reader.
- `session_id`, `agent_id`, and `run_id` are non-empty.
- `agent_id` and `run_id` are unique within the session.
- every artifact path is a directory containing a valid local `run.json` and
  `map/map_index.json`;
- units, handedness, and transform convention are present and supported;
- no agent is listed twice;
- a reference agent exists in `agents`.

The manifest may optionally contain an initial placement:

```yaml
initial_placement:
  robot_01:
    transform: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    type: sim3
    source: user
```

An initial placement is a prior, not proof of overlap. Automatic matching must
still verify any visual constraint before adding it to the global graph.

## 5. Agent artifact contract

A completed agent artifact keeps the current run layout and adds a versioned
manifest and local graph serialization:

```text
<agent-artifact>/
├── manifest.json
├── run.json
├── events.jsonl
├── trajectory.tum
├── camera_trajectory.tum
├── map_trajectory.tum
├── map_trajectory_final.tum
└── map/
    ├── map_index.json
    ├── graph.json
    └── submaps/*.npz
```

`manifest.json` identifies:

- `schema` and `schema_version`;
- `agent_id`, `run_id`, and optional `session_id`;
- `dataset`, `sequence`, `model`, and `config_sha256`;
- local coordinate frame and transform convention;
- timestamp and length units;
- list of artifact files with size and SHA-256 checksum;
- local run `status` and `quality_counters` (`poses`, `windows`, `loops_closed`, `pose_age_p50_s`, `pose_age_p95_s`).

The manifest is written atomically after local run completion (`events.jsonl` and
`map/graph.json` are closed first so `manifest.json` never hashes itself). A
partial or checksum-invalid artifact is rejected by fusion. Local source files
are treated as immutable input once the manifest is published.

## 6. Visual registration and PCM outlier rejection pipeline

When running in `auto` or `hybrid` mode (or online in `accord_coordinator`),
inter-agent constraints are discovered and filtered through a strict multi-stage
funnel before touching the global graph:

```mermaid
flowchart TD
    IN["Center views of agent submaps"] --> DESC["Extract XFeat keypoints + depth + 4-cell VLAD-lite global descriptor"]
    DESC --> VPR["Cross-agent Cosine Top-K Retrieval (optional prior spatial gate in hybrid mode)"]
    VPR --> MATCH["LighterGlue 2D-2D Feature Matching (min_matches >= 50)"]
    MATCH -->|"Below min_matches"| REJ["Rejected -> logged with reason in constraints.json"]
    MATCH --> PNP["EPnP RANSAC + 4x4 Spatial Tile Check + LM Refinement"]
    PNP -->|"PnP fail / <4 tiles / low inliers"| REJ
    PNP --> BI["Depth Consistency & Bidirectional Sim(3) Cycle Check"]
    BI -->|"Asymmetric or depth mismatch"| REJ
    BI --> PCM["PCM: Build Pairwise Sim(3) Consistency Graph per Agent Pair"]
    PCM --> CLIQUE["Bron-Kerbosch Maximum Clique (min_clique_size >= 2 without prior)"]
    CLIQUE -->|"Inconsistent or clique too small"| REJ
    CLIQUE --> ACC["Accepted Inter-Agent Constraints -> GlobalGraph"]
```

Key design choices:

- **Bidirectional Sim(3) cycle check**: evaluates both `a -> b` and `b -> a` and verifies `M_ab @ M_ba ≈ I` in Sim(3) (accounting for depth scale ratio `1 / scale`), eliminating one-way false PnP matches.
- **Pairwise Consistent Measurement Set Maximization (PCM)**: each verified match `(u_k, v_k)` implies a relative agent transform `T_Aa_Ab^(k) = T_Aa_uk @ M_uk_vk @ inv(T_Ab_vk)`. Two matches are consistent only if `sim3.log(inv(T_1) @ T_2)` falls within translation, rotation, and log-scale bounds. Only the largest mutually consistent clique enters optimization.
- **Full diagnostics**: every rejected candidate is preserved with its exact rejection reason (`too_few_matches`, `insufficient_inliers`, `poor_spatial_spread`, `depth_inconsistency`, `asymmetric_match`, `pcm_inconsistent`, `pcm_below_min_clique`) in `constraints.json`.

## 7. Global graph contract and optimization flow

```mermaid
flowchart LR
    subgraph COMP1["Gauge Connected Component (Solved)"]
        N1["robot_01/000000 (Fixed Gauge)"]
        N2["robot_01/000001"]
        N3["robot_02/000000"]
        N4["robot_02/000001"]
        N1 -->|"intra_agent (odometry + scale)"| N2
        N3 -->|"intra_agent (odometry + scale)"| N4
        N1 <-->|"inter_agent (PointFactor + ScaleFactor)"| N3
        N2 <-->|"inter_agent (PointFactor + ScaleFactor)"| N4
    end

    subgraph COMP2["Isolated Component (Skipped)"]
        N5["robot_03/000000"]
        N6["robot_03/000001"]
        N5 -->|"intra_agent"| N6
    end

    COMP1 --> BFS["BFS Spanning-Tree Sim(3) Init"] --> LM["Levenberg-Marquardt (5-DoF Graph or 7-DoF Sim3Graph)"]
    COMP2 --> UNR["Marked unregistered (disconnected_from_gauge)"]
```

- Nodes are namespaced as `<agent_id>/<submap_id>` and ordered deterministically.
- Edges carry explicit `provenance` (`intra_agent`, `inter_agent`, `prior`) and are deduplicated idempotently by endpoint IDs + `content_hash`.
- **BFS Spanning-Tree Initialization**: before nonlinear optimization, any agent lacking an `initial_placement` is initialized by propagating `T_source_target` along `inter_agent` edges from the reference gauge so large initial yaw/translation offsets converge reliably.
- **5-DoF vs 7-DoF**: `Graph` (`5-DoF`: translation, yaw, log-scale) preserves each agent's gravity-aligned roll/pitch from OpenVINS; `Sim3Graph` (`7-DoF`, `--dof 7`) additionally optimizes roll and pitch across agents to absorb slight IMU gravity-alignment discrepancies across independent runs.
- An inter-agent constraint record in `constraints.json` conforms to:

```json
{
  "source": "robot_01/000123",
  "target": "robot_02/000456",
  "type": "sim3",
  "T_source_target": [[...], [...], [...], [...]],
  "scale": 1.0,
  "inliers": 0,
  "inlier_ratio": 0.0,
  "reprojection_rmse_px": null,
  "depth_error_relative": null,
  "confidence": 0.0,
  "provenance": "visual",
  "verifier_version": "accord.pnp_xfeat.v1"
}
```

## 8. Fusion outputs and quality gates

A fusion job writes a new session artifact and never mutates its agent inputs:

```text
<session-output>/
├── manifest.json
├── global_map.ply
├── global_map_index.json
├── agent_poses.json
├── global_trajectories/
│   ├── robot_01.tum
│   └── robot_02.tum
├── constraints.json
└── report.json
```

When `--revisit` is enabled, `src/accord/mapper/revisit.py` runs cross-agent
depth scale agreement across all registered submaps (supporting heterogeneous
camera resolutions via shape-grouped projection) before voxel fusion.

Quality gates fail explicitly (while still writing `report.json`) when any of
these are violated:

- invalid manifest, missing files, or checksum mismatch;
- no valid global gauge;
- non-positive or non-finite scale;
- disconnected agent silently included in the global map;
- accepted visual constraint below minimum inliers (`30`) or inlier ratio (`0.25`);
- registration RMSE above the configured limit (`0.5 m`);
- non-finite or improper transform;
- empty fused map.

## 9. Online ROS 2 coordination flow

```mermaid
sequenceDiagram
    participant A1 as Agent 1 (accord_node)
    participant A2 as Agent 2 (accord_node)
    participant C as CoordinatorNode (accord_coordinator)
    participant TF as TF2 & RViz2

    Note over A1,A2: OpenVINS + DA3 run locally without network blocking
    A1->>C: SubmapSummary (compact: global_desc + sparse keypoints/depth + K)
    C->>C: Ingest idempotently -> Solve GlobalGraph (version 1)
    C-->>A1: AgentCorrection (agent_id=robot_01, version=1, T_G_A1=I)
    C->>TF: Broadcast TF global_map -> robot_01/map

    A2->>C: SubmapSummary (robot_02/000014)
    C->>C: VPR Top-K -> Bidirectional PnP -> PCM Clique -> Solve GlobalGraph (version 2)
    C-->>A1: AgentCorrection (version=2)
    C-->>A2: AgentCorrection (agent_id=robot_02, version=2, T_G_A2, scale)
    C->>TF: Broadcast TF global_map -> robot_02/map
```

- Agents never block local VIO/mapping on coordinator responses and never exchange dense `PointCloud2` clouds over the coordination topic.
- `AccordNode` enforces monotonic `version` checks when receiving `AgentCorrection` updates and namespaces its TF frames (`<agent_id>/map -> <agent_id>/base_link -> <agent_id>/camera_link`) when `namespace_frames:=true`.

## 10. Experimental results (EuRoC & Phone Rig)

### Phone Rig `vio13` (two-agent 10 s overlap split, 7-DoF + revisit)

| Global fused map (`vio13`, 10 s overlap) | Overlap & inter-agent loop constraints |
|---|---|
| ![Global fused map on Phone Rig vio13](multi-agent-vio13-overview.jpg) | ![Close-up of 10 s overlap and inter-agent constraints](multi-agent-vio13-overlap.jpg) |

*Agent 1 (`robot_01`, cyan, 88 submaps) and Agent 2 (`robot_02`, orange, 90 submaps) aligned automatically (`6.2 cm` translation RMSE, `1.39°` rotation RMSE, `1,494,617` fused points) with verified `inter_agent` loop edges shown in magenta.*

### Benchmark summary across recorded sessions

| Session | Mode / DoF | Registered | Accepted / Candidates | Trans. RMSE (cm) | Rot. RMSE (deg) | Scale (`A2`) | Fused Points |
|---|---|---:|---:|---:|---:|---:|---:|
| EuRoC `V1_01` split | `auto` / 5-DoF | 2 / 2 | 164 / 280 | 10.3 | 1.95 | 0.961 | 329,307 |
| EuRoC `V1_01` + `V1_02` | `auto` / 5-DoF | 2 / 2 | 199 / 460 | 14.3 | 3.30 | 0.992 | 507,424 |
| EuRoC `V1_01` + `V1_02` | `auto` / 7-DoF | 2 / 2 | 199 / 460 | 9.2 | 1.66 | 0.992 | 467,496 |
| EuRoC `V1_01` + `V2_01` (4 mo apart) | `auto` / 5-DoF | 2 / 2 | 51 / 460 | 12.6 | 2.09 | 0.943 | 605,915 |
| Phone Rig `vio13` (10 s overlap) | `auto` / 7-DoF | 2 / 2 | 5 / 440 | 6.2 | 1.39 | 1.046 | 1,494,617 |
| Disjoint `V1_01` + `beerlab` (negative) | `auto` / 5-DoF | 1 / 2 | 0 / 460 (0% FP) | — | — | — | 326,779 |

```mermaid
xychart-beta
    title "Inter-Agent Registration Translation RMSE (cm, lower is better)"
    x-axis ["V1 split 5DoF", "Room1 5DoF", "Room1 7DoF", "V1+V2 5DoF", "vio13 7DoF"]
    y-axis "Translation RMSE (cm)" 0 --> 16
    bar [10.3, 14.3, 9.2, 12.6, 6.2]
```

```mermaid
xychart-beta
    title "Inter-Agent Registration Rotation RMSE (deg, lower is better)"
    x-axis ["V1 split 5DoF", "Room1 5DoF", "Room1 7DoF", "V1+V2 5DoF", "vio13 7DoF"]
    y-axis "Rotation RMSE (deg)" 0 --> 4
    bar [1.95, 3.30, 1.66, 2.09, 1.39]
```

## 11. Backward compatibility

The existing commands and single-agent run format remain authoritative for
legacy runs. Multi-agent support is opt-in and must not require adding an
`agents` section to `config/accord.yaml` for a normal run.

Readers accept legacy runs that have no `manifest.json` when `allow_legacy=True`
and the caller supplies `agent_id` and `run_id` in the session manifest. Writers
emit the versioned `manifest.json` whenever multi-agent metadata (`agent_id`,
`run_id`, or `session_id`) is provided.

## 12. CLI & ROS 2 usage

Offline multi-session fusion:

```bash
# Record each agent run with stable agent_id / session_id
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_01_easy \
  --out runs/robot_01 --agent-id robot_01 --session-id warehouse_01
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_02_medium \
  --out runs/robot_02 --agent-id robot_02 --session-id warehouse_01

# Fuse via session manifest (auto / hybrid / prior) and inspect in Rerun
scripts/docker.sh python3 scripts/fuse_session.py \
  --session session.yaml --out runs/warehouse_01 --mode auto --dof 7 --revisit
./accord view-session runs/warehouse_01
```

Single-sequence 2-agent split benchmark (e.g., Phone Rig `vio13` with 10 s overlap):

```bash
make phone_rig RELEASE=/path/to/accord-phone-rig
scripts/docker.sh python3 scripts/run_split_multi_agent.py \
  --dataset rig_iphone --sequence vio13 --overlap 10 \
  --out runs/ma_vio13_iphone --weights thirdparty/da3_weights/base
./accord view-session runs/ma_vio13_iphone/fused
```

Online ROS 2 coordination:

```bash
ros2 launch accord_ros multi_agent.launch.py session_id:=warehouse_01
```
