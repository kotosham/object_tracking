# Model Setup and Checkpoints

These instructions concern the laptop or simulation host, not the Raspberry Pi.
Create the ROS-compatible ML environment described in
[Setup](https://github.com/kotosham/ar_project/blob/robust/docs/RUNBOOK.md#1-setup).

## GroundingDINO and MobileSAM

The primary backend needs both the `mobile_sam` Python package and
`mobile_sam.pt`. Obtain them from the
[MobileSAM repository](https://github.com/ChaoningZhang/MobileSAM). Place the
checkpoint in the source package's weight directory:

```text
~/ros2_ws/src/object_tracking/object_tracking/model_weights/mobile_sam.pt
```

The DINO segmentor searches the installed package share directory, the module's
adjacent weight directory, and the source-workspace weight directory. Large
checkpoints are not supplied by Git; confirm the startup log shows the intended
model and device.

GroundingDINO uses `IDEA-Research/grounding-dino-tiny`. Its lookup order is:

1. A valid local directory named by `GROUNDING_DINO_MODEL_DIR`.
2. A `grounding-dino-tiny` directory in the package's candidate weight directories.
3. A usable snapshot in the Hugging Face cache under `HF_HOME`.
4. The model identifier, allowing Transformers to resolve or download it.

For offline runs, provision the full Transformers snapshot before starting a
mission. A single `.pth` file is not a substitute for a Transformers model
directory with configuration and processor files.

Device selection is implemented in `dino_mobilesam_image_segmentation.py`:
without CUDA both models use CPU; with less than 6 decimal GB of GPU memory,
DINO uses CPU and MobileSAM uses CUDA; otherwise both use CUDA. Do not infer
actual devices from the laptop having a GPU.

## Optional Comparison Backends

YOLOE uses `yoloe-11s-seg.pt` and the MobileCLIP text encoder
`mobileclip_blt.ts`; consult `yoloe_image_segmentation.py` for resolution and
download behavior. CLIPSeg uses `CIDAS/clipseg-rd64-refined`, with an optional
local `clipseg-rd64-refined` snapshot. These are alternatives, not automatic
fallbacks from the DINO mode. There is no Florence-2 download executable in
this branch.

Record model source, checkpoint revision, Python packages, device placement,
thresholds, and warm-up policy with new experiments. Historical FLAT runtime
telemetry has a known zero-on-no-detection bias; see the
[Experiment Protocol](https://github.com/kotosham/ar_project/blob/robust/docs/VLM_EXPERIMENT_PROTOCOL.md).
