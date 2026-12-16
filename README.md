# Accord

Dense metric mapping from one camera and an IMU, online, with loop closure. An OpenVINS filter tracks the camera; Depth Anything 3 gives depth for windows of keyframes; each window is anchored to metric scale by the filter's points and placed as a submap in a pose graph that loop closures correct; at export, the overlaps between submaps correct the map once more.

## Quick start

```bash
git clone --recursive https://github.com/be2rlab/ACCORD.git && cd ACCORD
make setup                         # once, about an hour: the image, OpenVINS, its binding, DA3-Giant, XFeat
make euroc SEQS=V1_01_easy         # one EuRoC room
./accord run V1_01_easy --viz      # live, with the viewer; then the map is exported and scored
```

The run prints the viewer's address (http://localhost:9090/...) and ends with its scores; its directory is
`runs/V1_01_easy`. `make help` lists every setup target, `./ACCORD` with no argument every command.

## Setup

Linux, Docker with the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/),
an NVIDIA GPU (6 GB for DA3-Base, 24 GB for DA3-Giant), about 30 GB of disk, and `git`, `make` and Python 3 on the host.
Nothing else is installed on the host: everything runs in the image.

```bash
git clone --recursive https://github.com/be2rlab/ACCORD.git && cd ACCORD
make setup                      # image, OpenVINS, its Python binding, DA3-Giant weights, XFeat (about an hour, once)
make weights MODEL=base         # a smaller model for a smaller GPU (Default Giant)
```

## Data

| dataset | fetch | sequences |
|---|---|---|
| EuRoC (Vicon rooms) | `make euroc SEQS='V1_01_easy V2_01_easy'` | `V1_01_easy` ... `V2_03_difficult` |
| TUM-VI | `make tumvi SEQS='room1 room4'` | `room1` ... `room6` |
| ORI (Oxford Robotics Institute) | `make ori SEQS='r01 r02'` | `r01` ... `r05` |
| Hilti-Oxford | `make hilti SEQS='exp18 exp16 exp21'` | `exp01` ... `exp21` ([config/hilti/README.md](config/hilti/README.md)) |
| Oxford Spires | `make spires SEQS='cc03 cc05'` | `cc02`, `cc03`, `cc05` |
| the phone rig (Note 9 and iPhone) | download it, then `make phone_rig RELEASE=<its folder>` | `vio01` ... `vio13`, as `rig_android` and `rig_iphone` (the Note 9 has no `vio03`) |
| RealSense bag | `scripts/convert_realsense.py` (its docstring) | your recordings, rig in `config/realsense` |
| iPhone (Stray Scanner) | `python3 scripts/convert_iphone.py data/Iphone/ID` (`--rig`, `--turn` for another phone or one held in landscape) | your recordings, rig in `config/iphone` |
| your own camera + IMU | ASL layout in `data/custom/SEQ/mav0` (`cam0/data/<ns>.jpg`, `imu0/data.csv`) | rig in `config/phone` |

ORI, Hilti-Oxford and Oxford Spires come with a laser scan; `make` converts them and builds the reference the map is scored
against. The phone rig's reference is a LiDAR phone's RTAB-Map graph and map, which reach only about 3.5 m from its track:
its maps are scored without their points more than 3 m from the track, and the share left out is reported
(`beyond_reach` in `surface.json`).

## Run, with the viewer

`./accord run SEQ --dataset NAME` runs the system live at sensor rate, then exports the map and scores it. `--viz` opens a
viewer beside the run: open http://localhost:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy (the run prints it).

```bash
./accord run V1_01_easy --viz                                   # EuRoC
./accord run room4 --dataset tumvi --viz                        # TUM-VI
./accord run r01 --dataset ori --rate 0.3 --viz                 # ORI: two-megapixel frames, at 0.3 of real time
./accord run exp18 --dataset hilti --viz                        # Hilti-Oxford
./accord run cc03 --dataset spires --viz                        # Oxford Spires
./accord run vio07 --dataset rig_iphone --viz                   # the phone rig: the iPhone's recording of walk vio07
./accord run vio07 --dataset rig_android --viz                  #                the Note 9's
./accord run NAME --dataset realsense --viz                     # a converted RealSense bag
./accord run NAME --dataset iphone --viz                        # a converted iPhone recording
./accord run NAME --dataset custom --viz                        # your own recording
```

The depth model is the paper's, DA3-Giant; add `--weights thirdparty/da3_weights/base` for DA3-Base,
`--set mapping.online_correction=true` to correct the map while it is built, `--out RUN` to choose the run directory
(default `runs/SEQ`). Every option is in `python3 scripts/run.py --help`; every setting in
[config/accord.yaml](config/accord.yaml).

```bash
./accord view runs/V1_01_easy                     # a finished run, or one still running
./accord view runs/V1_01_easy --save tour.rrd     # a file, to open with `rerun tour.rrd`
./accord map runs/V1_01_easy --no-correction --out runs/V1_01_easy/map_fused.ply   # the map as built
./accord score runs/V1_01_easy
```

## ROS 2 wrapper

The ROS 2 Humble wrapper in [ros2/accord_ros](ros2/accord_ros) connects one camera and one IMU to the online engine.
It subscribes to `sensor_msgs/msg/Image` and `sensor_msgs/msg/Imu` and publishes:

| Output | Default | Description |
|---|---|---|
| `nav_msgs/msg/Odometry` | `/accord/odometry` | Corrected body pose |
| TF | `map -> base_link -> camera_link` | World, body and camera frames |
| `sensor_msgs/msg/PointCloud2` | `/accord/points` | Coloured live map, when mapping is enabled |

The point cloud is the mapper's bounded active map, not the complete final export. It is republished every
`pointcloud_publish_period_s` (default 1 s), including for late subscribers. Images are converted to `mono8` for
tracking and depth inference and to `rgb8` for map colour; monochrome input produces a grayscale map.

### Prepare and run the node

Complete [Setup](#setup) first. `make setup` builds and installs the wrapper in the ACCORD image; after changing wrapper
source, rebuild with `make image`. Fetch another depth model with `make weights MODEL=base` if needed.

Camera and IMU timestamps must share a clock and increase monotonically within each stream; IMU samples must reach or
pass each image timestamp. Select a rig whose camera and IMU calibration, extrinsics, image resolution and units match
your hardware. In particular, [the RealSense rig](config/realsense/estimator_config.yaml) is a calibration for a
specific device and must not be assumed valid for every RealSense camera.

For example, open an ACCORD container and run the node for a RealSense colour camera and combined IMU:

```bash
ACCORD_DOCKER_ARGS="--network host -e ROS_DOMAIN_ID=0" ./accord shell
```

Inside the container:

```bash
ros2 run accord_ros accord_node --ros-args \
  -p accord_root:=/workspace \
  -p rig_config:=config/realsense/estimator_config.yaml \
  -p image_topic:=/camera/camera/color/image_raw \
  -p imu_topic:=/camera/camera/imu \
  -p model:=thirdparty/da3_weights/base
```

Use your own rig and topic names as appropriate. Omit `model` to use the model in
[config/accord.yaml](config/accord.yaml), DA3-Giant by default, or set it to `thirdparty/da3_weights/giant`.
Add `-p mapping_enabled:=false` for visual-inertial odometry without loading the depth model or publishing the cloud.
Other parameters include `config`, `output_dir`, `odometry_topic`, `pointcloud_topic`,
`pointcloud_publish_period_s`, `world_frame`, `base_frame` and `camera_frame`.

Runs are saved to `runs/ros2_<timestamp>` by default. After stopping the node, export the saved submaps on the host with
`./accord map runs/ros2_<timestamp>`, producing `map.ply` in the run directory.

### Play a ROS 2 bag

Start the node before playback. In another host terminal, open a second container in the same ROS domain:

```bash
ACCORD_GPUS=none ACCORD_DOCKER_ARGS="--network host -e ROS_DOMAIN_ID=0" ./accord shell
```

Inside that container, for example:

```bash
ros2 bag info data/ros2bags/beerlab
ros2 bag play data/ros2bags/beerlab --topics \
  /camera/camera/color/image_raw /camera/camera/imu
```

Replace the bag path and topic names with those in your recording. The example plays only the two input topics, so
other recorded message types are not required for playback. The bag must be accessible under the mounted repository;
check that its calibration and image resolution match the chosen rig.

### Visualize in RViz2

![ACCORD point cloud in RViz2](docs/accord-rviz2.png)

On a Linux host with X11 or XWayland, build the optional RViz2 image:

```bash
make rviz2-image
```

The image copies [config/rviz2/accord.rviz](config/rviz2/accord.rviz) at build time and opens it by default. In another
host terminal, launch RViz2 in the same `ROS_DOMAIN_ID` as the node and bag player:

```bash
docker run --rm -it --network host --ipc host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e DISPLAY -e XAUTHORITY=/tmp/.Xauthority \
  -e ROS_DOMAIN_ID=0 \
  -e LIBGL_ALWAYS_SOFTWARE=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.Xauthority:ro" \
  accord/rviz2:humble
```

The host X11 display and Xauthority file must exist and be readable; Docker Desktop, remote displays and native Wayland
may need a different GUI setup. Software rendering avoids exposing the GPU but can be slow. The ACCORD containers use
`--ipc host` automatically; the RViz2 container also needs it for the default DDS shared-memory transport. All
containers above use host networking. If changing the domain ID, set the same value in every container.

The saved configuration uses **Fixed Frame** `map`, a **PointCloud2** display on `/accord/points`, **Best Effort**
reliability and the **RGB8** colour transformer. Adapt these if you change the node's frame or topic parameters.
The cloud appears only after mapping produces a live map. If it does not appear, check the node logs, domain ID, DDS
discovery, IPC and the PointCloud2 QoS.

## Multi-agent mapping

ACCORD supports combining multiple independent camera-IMU runs into one consistent Sim(3) global map and trajectory set, both offline and online over ROS 2 (see [docs/MULTI_AGENT_MAPPING.md](docs/MULTI_AGENT_MAPPING.md) for the full design contract).

| Global fused map (`vio13`, 10 s overlap) | Overlap & inter-agent loop constraints |
|---|---|
| ![ACCORD multi-agent fused map on Phone Rig vio13](docs/multi-agent-vio13-overview.jpg) | ![Close-up of the 10-second overlap and inter-agent constraints](docs/multi-agent-vio13-overlap.jpg) |
| **4-agent cross-device `vio11` (`4/4` aligned, `0.229 m` ATE)** | **3-agent cross-device `vio13` (`3/3` aligned, `0.507 m` ATE)** |
| ![4-agent multi-session map on Phone Rig vio11](docs/multi-agent-vio11-4agent.jpg) | ![3-agent cross-device map on Phone Rig vio13](docs/multi-agent-vio13-3agent.jpg) |
| **2-agent indoor corridors `vio01` (iPhone + Samsung)** | **2-agent EuRoC Room 1 (`V1_01` + `V1_02`, `0.031 m` ATE)** |
| ![2-agent cross-device corridor map on Phone Rig vio01](docs/multi-agent-vio01-cross-device.jpg) | ![2-agent indoor Vicon room map on EuRoC Room 1](docs/multi-agent-euroc-room1.jpg) |
| **2-agent cross-trajectory `vio03` + `vio04` (overview)** | **2-agent cross-trajectory `vio03` + `vio04` (top-down)** |
| ![2-agent cross-trajectory courtyard map on Phone Rig vio03 and vio04](docs/multi-agent-vio03-vio04-overview.jpg) | ![Top-down view of distinct vio03 iPhone and vio04 Samsung trajectories](docs/multi-agent-vio03-vio04-topdown.jpg) |

*Multi-agent Rerun visualizations (`--mode auto --dof 7 --revisit`): each trajectory uses a distinct per-agent color (cyan, orange, green, pink), white markers show submap graph nodes, and magenta edges show verified `inter_agent` Sim(3) constraints.*

### Implemented capabilities

- **Immutable run artifacts & graph serialization**: passing `--agent-id`, `--run-id`, and `--session-id` to `scripts/run.py` or `accord_node` emits a SHA-256 verified `manifest.json` alongside `map/graph.json` (`accord.local_graph` v1) without altering single-agent behaviour. Existing legacy runs without `manifest.json` remain readable.
- **Session manifest & N-agent offline fusion (`./accord fuse`)**: validates `accord.multi_agent` v1 session files for 2, 3, 4+ agents, verifies input checksums, and supports `prior`, `auto` (no initial placement required), and `hybrid` modes while keeping source runs read-only.
- **Two-stage registration & drift-adaptive PCM**: extracts compact L2-normalized global descriptors (`src/accord/multi_agent/descriptors.py`), handles dark/featureless fallback frames safely (`retrieval.py`), verifies geometry bidirectionally with XFeat + LightGlue PnP (`src/accord/mapper/matching.py`), filters outliers with drift-adaptive loop-cycle PCM (Tomita branch-and-bound max clique in `pcm.py`), and runs Stage-2 pose-guided spatial refinement (`find_pose_guided_constraints`) with local-neighborhood PCM and post-solve outlier pruning.
- **Global Sim(3) pose graph & quality gates**: optimizes connected components rooted at the fixed reference gauge in 5-DoF or 7-DoF (`Sim3Graph`, `--dof 7`) with quality-weighted `PointFactor`s, unary `GravityFactor` alignment (`--gravity-prior-deg`), and metric scale anchoring, marks disconnected agents as `unregistered` without polluting the map, and enforces quality gates in `report.json` and `constraints.json`.
- **Fast cross-agent revisit depth correction & weighted fusion (`--revisit`)**: uses frustum/FOV-culled `Agreement`, outlier depth-frame pruning (`agr.rejected()`), and confidence/inverse-depth-squared weighted voxel fusion across heterogeneous camera resolutions (`src/accord/mapper/revisit.py`, `fusion.py`).
- **Multi-agent Ground-Truth evaluation & Rerun visualization**: `./accord score-session` evaluates solo vs Joint Multi-Agent ATE, Cross-Agent Alignment, and Surface Chamfer/F1; `./accord view-session` serves the live interactive Rerun viewer; and `scripts/render_session_preview.py` renders static high-resolution Rerun-style 3D previews.
- **Sequence-split benchmark helper (`scripts/run_split_multi_agent.py`)**: splits any recorded sequence (such as Phone Rig `vio13` or EuRoC `V1_01_easy`) into overlapping segments, runs each agent independently, and fuses them automatically.
- **Online ROS 2 coordination (`accord_coordinator`)**: subscribes to compact `SubmapSummary` messages (`ros2/accord_ros/accord_ros/protocol.py`, never dense `PointCloud2`), incrementally registers agents with VPR + loop-cycle PCM + `GlobalGraph`, publishes monotonic `AgentCorrection` updates, and broadcasts `global_map -> <agent_id>/map` TF frames (`ros2/accord_ros/launch/multi_agent.launch.py`).

### Multi-scene & N-agent Ground-Truth benchmark (`--mode auto --dof 7 --revisit`)

| Scene | Agents | Reg. | Accepted / Rejected | Solo ATE (m) | Joint ATE (m) | Surface Chamfer / F1@20cm |
|---|---:|---:|---:|---:|---:|---:|
| EuRoC `V1_01` + `V1_02` (indoor Vicon) | 2 | 2 / 2 | 352 / 323 | 0.042 / 0.044 | **0.031** | 0.464 m / 0.638 |
| EuRoC `V1_01` split (indoor Vicon) | 2 | 2 / 2 | 294 / 119 | 0.036 / 0.089 | **0.049** | 0.549 m / 0.556 |
| Phone Rig `vio01` (iPhone + Samsung, corridor) | 2 | 2 / 2 | 80 / 520 | 0.881 / 0.423 | **0.674** | 0.184 m / **0.675** |
| Phone Rig `vio03` + `vio04` (iPhone + Samsung, diff. routes)\* | 2 | 2 / 2 | 150 / 877 | 1.233 / 0.510 | **0.914** | 0.246 m / **0.672** |
| Phone Rig `vio11` (iPhone + Samsung, daylight) | 2 | 2 / 2 | 311 / 546 | 0.277 / 0.284 | **0.236** | 0.178 m / **0.770** |
| Phone Rig `vio11` (2x iPhone + 2x Samsung) | **4** | **4 / 4** | **491 / 2290** | 0.230–0.242 | **0.229** | **0.174 m / 0.772** |
| Phone Rig `vio13` (iPhone + Samsung, night) | 2 | 2 / 2 | 262 / 1081 | 1.157 / 1.544 | **0.511** | **0.168 m / 0.683** |
| Phone Rig `vio13` (2x iPhone + Samsung, night) | **3** | **3 / 3** | **252 / 1633** | 0.688 / 0.723 / 1.544 | **0.507** | **0.170 m / 0.680** |
| Disjoint `V1_01` + `beerlab` (negative control) | 2 | 1 / 2 | 0 / 460 (0% FP) | — | — | — |

\* *`vio03` (`rig_iphone`, 238 s) and `vio04` (`rig_android`, 316 s) are two separate walks with independent RTAB-Map references (`vio04`'s reference has no long-range loop closure); their reference frames are aligned via rigid LiDAR-to-LiDAR ICP (60.2% overlap, 0.078 m median residual; 0.099 m / 0.31° from ACCORD's visual alignment) for joint ATE and combined surface scoring.*

### Usage examples

**1. Multi-session offline fusion, GT scoring, & Rerun preview:**

```bash
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_01_easy \
  --out runs/ma_v1_01 --agent-id robot_01 --run-id run_v1_01 --session-id euroc_room1
python3 scripts/run.py --dataset euroc --data data/euroc --sequence V1_02_medium \
  --out runs/ma_v1_02 --agent-id robot_02 --run-id run_v1_02 --session-id euroc_room1

# Fuse with two-stage VPR+PCM, 7-DoF Sim(3) solve, and revisit correction (GPU recommended for XFeat)
scripts/docker.sh python3 scripts/fuse_session.py \
  --session runs/euroc_room1.yaml --out runs/euroc_room1_fused_v3 --mode auto --dof 7 --revisit

# Score against ground truth & inspect in Rerun (or render a static preview image)
./accord score-session runs/euroc_room1_fused_v3 --session runs/euroc_room1.yaml
./accord view-session runs/euroc_room1_fused_v3
ACCORD_GPUS=none scripts/docker.sh python3 scripts/render_session_preview.py \
  --session runs/euroc_room1_fused_v3 --out preview.jpg
```

**2. Split a single sequence (e.g., Phone Rig `vio13` with 10 s overlap) into two agents:**

```bash
make phone_rig RELEASE=/path/to/phone_rig_dataset
scripts/docker.sh python3 scripts/run_split_multi_agent.py \
  --dataset rig_iphone --sequence vio13 --overlap 10 \
  --out runs/ma_vio13_iphone --weights thirdparty/da3_weights/base
./accord view-session runs/ma_vio13_iphone/fused
```

**3. Online ROS 2 coordination (after `make image`):**

```bash
ACCORD_DOCKER_ARGS="--network host -e ROS_DOMAIN_ID=0" ./accord shell
ros2 launch accord_ros multi_agent.launch.py session_id:=warehouse_01
```

## Scoring and ablation

[docs/SCORING.md](docs/SCORING.md): `scripts/score.sh RUN...` scores runs and prints the table.
[docs/ABLATION.md](docs/ABLATION.md): `scripts/ablation.sh ARM...` runs the paper's ablation.

## Reproducing the paper

The paper's runs use [config/accord.yaml](config/accord.yaml) and the rig files of `config/` as they are, with DA3-Giant
(the default, which `make setup` fetches). Beyond them a run is given:

- `--weights thirdparty/da3_weights/giant`, on every dataset; ORI also `--rate 0.3` (its two-megapixel frames);
- nothing per sequence. The update at rest is on for Hilti-Oxford only (`standstill.rigs`), chosen on its development
  sequences, and every rig keeps the IMU noise its file carries;
- the map of the main table is corrected at export (the default); the correction while the map is built
  (`--set mapping.online_correction=true`) is scored as `surface_online.json`, the *live* column;
- three runs per sequence, each on an otherwise idle machine: the mapper drops windows when the GPU is busy, so load
  changes the map.

| results | command |
|---|---|
| main table, every public dataset | `scripts/paper.sh euroc tumvi ori hilti spires` |
| the phone rig, both phones, every recording | `scripts/paper.sh rig_android rig_iphone` |
| cumulative ablation | `scripts/ablation.sh none anchor system` |
| simpler alternatives, reference poses, no loop closure | `scripts/ablation.sh global videpth refposes noloops` |
| depth models | `scripts/ablation.sh base large giant` |
| correction while the map is built | `scripts/ablation.sh online` |

`scripts/summarize.py` prints the mean over sequences of the mean over runs, with the paper's failure rule
([docs/SCORING.md](docs/SCORING.md)). Where the paper differs from the summary: on Hilti-Oxford it scores maps on the three
scanned evaluation sequences (exp18, exp16, exp21) and the trajectory at the surveyed control points where the reference is
sparse (both in each run's reports), and it ran the simpler alternatives once per ORI sequence. Live runs depend on
timing, so a rerun differs a little from the paper's.

## Licence

GPL-3.0, as OpenVINS. The Depth Anything 3 weights have their own: base is Apache-2.0; large and giant, the default, are CC BY-NC
4.0 (non-commercial).
