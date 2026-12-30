# Vision-Language Perception and Action Planning

Perception and high-level object-search planning for ROS 2 Jazzy. The `robust`
branch works with the companion
[ar_project repository](https://github.com/kotosham/ar_project/tree/robust),
which provides the robot, simulation, navigation skills, and mission interface.

## Components and Modes

| Package | Role |
| --- | --- |
| `object_tracking` | Text-conditioned segmentation, continuous target tracking, `DetectTarget` action server, Set-of-Mark rendering. |
| `planner_orchestrator` | Semantic query resolution, Qwen API client, atomic-action planning, corridor memory, target locks, execution guards. |
| `object_tracking_msgs` | Mission, detection, candidate, and planning interfaces shared by both repositories. |

**FLAT** is the base vision language module: a text-conditioned detector feeds a
fixed scan and geometric frontier-search policy. **VLA** is the modular
vision-language-action system: Qwen selects atomic actions from visual and
map observations, then the shared navigation skills execute them. VLM means
vision-language model. Code and log identifiers retain the name `vlm` for VLA;
the operator flag is `false` for FLAT and `true` for VLA.

## Simulation and Physical Robot

All installation and launch commands are maintained in one companion
[Runbook](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md),
with separate Sim and Real sections.

| | Simulation | Physical Robot |
| --- | --- | --- |
| Complete launch sequence | [Sim section](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#2-sim) | [Real section](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#3-real) |
| Execution host | Gazebo host | Edge laptop; navigation and motors on Pi |
| Clock | `use_sim_time=true` | `use_sim_time=false` |
| RGB-D inputs | Simulated `/camera/camera/*` | Laptop-local `/camera_edge/*` |
| FLAT detector | Direct `rgb_tracker_node` with simulation time | `sam_node.launch.py` in continuous mode |
| VLA detector and planner | Started by `vlm_sim_bringup.launch.py start_edge:=true` | Separate action detector and orchestrator terminals |

Do not substitute the hardware detector command into simulation: the clock and
image topics differ. `sam_node.launch.py` currently does not expose
`use_sim_time`; the simulation instructions start its node directly.
Do not run two base bringups or two target publishers for the same mission.

FLAT requires the continuous target stream; the action detector alone cannot
replace it. VLA additionally requires the orchestrator and API credentials.
Both modes use the shared `fleet_comms send_mission` command described in the
runbook. Keep laptop consumers on `/camera_edge/*` during physical runs.

## Perception Backends

| Interface | DINO mode | Alternative |
| --- | --- | --- |
| Action detector | `model_mode:=dino`: target query and fixed office context vocabulary | `model_mode:=yoloe` |
| Continuous tracker | `model_mode:=dino_mobilesam` | `clip`, `yoloe` |

The legacy action-server name `hybrid_dino_yoloe` maps to DINO; it does not add a
YOLOE fallback. The continuous tracker uses a different mode name. Florence-2
is not an implemented backend.

The experiment target threshold is 0.60. Context objects use a lower threshold
and support corridor selection, not destination selection. A high score is not
a calibrated probability of correctness. An RGB detection also needs valid
aligned depth before becoming a metric navigation target.

## Setup, Architecture, and Results

- [Workspace and ML Setup](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#1-setup).
- [Model Weights](docs/model_weights.md): checkpoint layout, lookup order, and optional backends.
- [Architecture Summary](docs/architecture/README.md) and [Shared Interfaces](https://github.com/kotosham/ar_project/blob/robust/docs/architecture/REPOS_INTERFACES.md).
- [Experiment Protocol](https://github.com/kotosham/ar_project/blob/robust/docs/VLM_EXPERIMENT_PROTOCOL.md): five physical scenes, manual labels, success counts, progress variability, and timing limitations.

Model weights and `vlm.env` are not committed. Keep ML inference on the laptop;
the Pi only needs the shared message package from this repository.
