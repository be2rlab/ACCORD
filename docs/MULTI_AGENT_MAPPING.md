# Multi-agent mapping design contract

Status: Implemented (Phases 0–6)

This document defines the first implementation contract for combining independent
ACCORD runs. It deliberately does not change the single-agent mapping pipeline.
The first implementation target is deterministic offline fusion; online ROS 2
coordination is a later phase built on the same artifacts.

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
`robot_01/000123` to prevent collisions.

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

The global placement of a local trajectory pose follows the same composition.
The artifact must store the convention explicitly; consumers must not infer it
from a field name alone.

### Gauge

The global graph has exactly one fixed gauge. By default, the first registered
agent's first accepted submap is fixed at identity:

```text
T_G_Areference = I
```

A session may select another reference agent, but it must record that choice in
the session manifest. An agent with no path to the fixed gauge is reported as
`unregistered`; it must not be silently placed into the global map.

### Sim(3)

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
manifest. The intended layout is:

```text
<agent-artifact>/
├── manifest.json
├── run.json
├── events.jsonl
├── trajectory.tum
├── camera_trajectory.tum
├── map_trajectory.tum
└── map/
    ├── map_index.json
    └── submaps/*.npz
```

`manifest.json` must identify:

- `schema` and `schema_version`;
- `agent_id`, `run_id`, and optional `session_id`;
- local coordinate frame and transform convention;
- timestamp and length units;
- calibration/rig, ACCORD config, and model identifiers or hashes when known;
- list of artifact files with size and SHA-256 checksum;
- local run status and quality counters.

Descriptors, thumbnails, or sparse geometry needed for later candidate retrieval
may be added under `descriptors/`. Their privacy and retention policy must be
explicit. Dense payloads are not sent through visualization topics.

The manifest is written atomically after local run completion. A partial or
checksum-invalid artifact is rejected by fusion. Local source files are treated
as immutable input once the manifest is published.

## 6. Global graph contract

The global graph contains namespaced local submap nodes:

```text
<agent_id>/<submap_id>
```

Each node retains its local pose and receives a global placement during solve.
Edges have explicit provenance:

- `intra_agent`: copied from the local run;
- `inter_agent`: verified cross-agent observation;
- `prior`: user/external initial placement or scale prior.

An inter-agent constraint must contain at least:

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
  "verifier_version": "..."
}
```

Only accepted constraints enter optimization. Candidate and rejected matches
are retained in a diagnostic report, not silently discarded. Duplicate edges
must be idempotent and identified by endpoint IDs plus a measurement/content
hash.

The initial global solver may use the existing graph infrastructure after it is
extended to accept namespaced keys. It must check:

- one and only one fixed gauge;
- all accepted nodes are connected to the gauge;
- finite measurements and positive scales;
- proper rotations;
- robust loss for visual constraints;
- deterministic ordering of nodes and edges.

## 7. Fusion outputs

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

The output must distinguish:

- registered agents and their solved `T_G_Ai`;
- unregistered agents and the reason they were excluded;
- accepted, rejected, and deferred constraints;
- graph and fusion quality metrics;
- solver configuration and schema versions.

A global map is valid only if its report passes configured quality gates. A
session with no verified inter-agent constraint may still export separate local
maps, but must not claim that they form one connected global map.

## 8. Quality gates

The first fusion implementation should fail explicitly when any of these are
violated:

- invalid manifest, missing files, or checksum mismatch;
- no valid global gauge;
- non-positive or non-finite scale;
- disconnected agent silently included in the global map;
- accepted visual constraint below minimum inliers/inlier ratio;
- registration RMSE above the configured limit;
- non-finite or improper transform;
- empty fused map.

The report should always include, even on failure:

- number of agents and registered agents;
- number of candidate/accepted/rejected constraints;
- graph node/edge/component counts;
- translation, rotation, and scale residual statistics;
- fused point count and per-agent contribution;
- input/output artifact identifiers.

## 9. Backward compatibility

The existing commands and single-agent run format remain authoritative for
legacy runs. Multi-agent support is opt-in and must not require adding an
`agents` section to `config/accord.yaml` for a normal run.

Readers must accept legacy runs that have no multi-agent manifest by treating
them as a single agent only when the caller supplies the `agent_id` and run
identity externally. Writers must use the versioned manifest once multi-agent
metadata is available.

## 10. Implementation order after P0

1. Add manifest/schema validation and artifact generation without changing local
   mapping behavior.
2. Implement offline fusion with user-supplied `T_G_Ai` placements.
3. Add namespaced global graph and deterministic report generation.
4. Refactor reusable feature/geometric verification from local loop closure.
5. Add automatic inter-agent constraints.
6. Add centralized ROS 2 coordination and versioned corrections.

Peer-to-peer optimization is explicitly deferred until the centralized/offline
artifact and global graph contracts are stable.

## 11. CLI & ROS 2 usage

Offline multi-agent fusion:

```bash
# Record each agent run with stable agent_id / session_id
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_01_easy \
  --out runs/robot_01 --agent-id robot_01 --session-id warehouse_01
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_02_medium \
  --out runs/robot_02 --agent-id robot_02 --session-id warehouse_01

# Fuse via session manifest (auto / hybrid / prior) and inspect in Rerun
./accord fuse --session session.yaml --out runs/warehouse_01 --mode hybrid --revisit
./accord view-session runs/warehouse_01
```

Online ROS 2 coordination:

```bash
ros2 launch accord_ros multi_agent.launch.py session_id:=warehouse_01
```
