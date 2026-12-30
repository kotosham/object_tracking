# Perception and Planner Architecture

This repository supplies perception and action planning. The canonical
navigation and deployment documentation is in the companion
[ar_project robust branch](https://github.com/kotosham/ar_project/tree/robust/docs).

## Deployment Environments

- **Simulation:** one Gazebo host, simulation time, simulated `/camera/camera/*`. Follow the [Sim section](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#2-sim).
- **Physical robot:** inference and planner on the laptop, navigation skills on Pi, wall-clock time, laptop-local `/camera_edge/*`. Follow the [Real section](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#3-real).

RTAB-Map and camera-relay launches belong to `ar_project`, even though their
processes run on the laptop. Repository ownership is not the same as host
placement.

## Runtime Paths

```text
FLAT:
text -> continuous DINO/MobileSAM -> /target_pixel with depth
     -> coordinator scan/frontiers/approach -> Nav2

VLA (runtime name: vlm):
text -> semantic resolver -> target query and context detection
     -> Qwen(camera, map, marks, history) -> atomic action
     -> execution guards and navigation skills -> Nav2
```

The VLA ensemble selects actions rather than wheel velocities. Target metric
locks persist across visual loss; context objects rank exploration directions
and are not approach goals. Geometry and costmap checks remain independent of
the model's rationale.

FLAT needs `rgb_tracker_node`; the action detector alone does not provide its
continuous target stream. VLA uses `detect_target_server` and
`planner_orchestrator`. A two-call confirmation filter in the VLA planner does
not establish a matching two-independent-frame protocol for FLAT.

## Further Reading

- [Architecture and Host Placement](https://github.com/kotosham/ar_project/blob/robust/docs/architecture/README.md).
- [Modes and Guards](https://github.com/kotosham/ar_project/blob/robust/docs/architecture/MODES.md).
- [Data Flow](https://github.com/kotosham/ar_project/blob/robust/docs/architecture/DATA_CONTRACTS.md).
- [Interface Inventory](https://github.com/kotosham/ar_project/blob/robust/docs/architecture/REPOS_INTERFACES.md).
- [Results and Limitations](https://github.com/kotosham/ar_project/blob/robust/docs/VLM_EXPERIMENT_PROTOCOL.md).

The default planning loop is synchronous (`async_replan=false`). The planner
is an HTTP client to a configurable OpenAI-compatible endpoint. Its local
fallback policy requires the laptop process to remain alive; it is not evidence
of seamless full-system operation after laptop or Wi-Fi loss.
