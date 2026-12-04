# FFEM Demo and Reproducible Benchmark Guide

This guide separates **what can be demonstrated now** from **what still needs a real dataset or target-hardware run**. Do not copy synthetic replay numbers into a research claim as if they were CARLA or real-sensor results.

## 1. What is available

| Evidence | Available workflow | What it proves | What it does not prove |
|---|---|---|---|
| Core replay | `scripts/run_replay.py` | Pipeline runs on deterministic synthetic LiDAR frames | Accuracy on a real dataset or live sensor |
| Rerun recording | `scripts/run_replay.py --recording ...` | A replay can be inspected frame by frame | A live CARLA experiment |
| Replay benchmark | `scripts/benchmark_replay.py` | Runtime and map-size comparison across uniform-fine, uniform-coarse and FFEM modes on the same synthetic replay | Live sensor throughput or end-to-end CARLA performance |
| SemanticPOSS evaluation | `scripts/evaluate_segmentation.py` | Held-out semantic metrics when dataset and checkpoint are supplied | Results until the evaluation is actually run |
| ROS 2 / CARLA path | `ros2/ffem_lidar_mapping` and `sim/carla/` | Integration path for live point clouds, mapping, planning and visualization | A successful run on another machine without the external dependencies |
| Browser dashboard | `scripts/live_dashboard.py` + `dashboard/` | Live visualization of subscribed ROS 2 topics | A publicly hosted dashboard; it runs locally |

## 2. Headless smoke test

From the repository root, use the same Python interpreter for installation and execution:

```bash
python3 --version
python3 -m pip install -e .
python3 scripts/run_replay.py --frames 100 --no-rerun
python3 -m pytest tests/unit -q
```

The replay uses the deterministic synthetic input path. Treat this as a software smoke test, not as a real-world accuracy benchmark.

## 3. Create a visual replay recording

Install the optional visualization dependencies and generate an Rerun recording:

```bash
python3 -m pip install -e ".[visual]"
mkdir -p outputs
python3 scripts/run_replay.py \
  --frames 300 \
  --open3d \
  --recording outputs/ffem_demo.rrd
```

Open the generated `outputs/ffem_demo.rrd` in the Rerun Viewer. Keep the recording local unless it is small enough and appropriate to publish. For a portfolio demo, capture a short screen recording that shows:
- incoming LiDAR points;
- elevation and adaptive-cell views;
- moving points / tracks where present;
- map refinement over time;
- the risk-aware path if running the integrated ROS 2/CARLA setup.

Label a synthetic replay as **synthetic replay** in the video and its caption. Do not imply that it was recorded from a physical rover or a live CARLA run.

## 4. Reproduce the map/runtime comparison

Run the same deterministic replay for each mapping mode:

```bash
python3 scripts/benchmark_replay.py \
  --backend auto \
  --checkpoint models/checkpoints/semanticposs_range_model.pt \
  --frames 300 \
  --output outputs/replay_benchmark.json
```

The report compares:
- `uniform_fine`: fixed fine-resolution grid;
- `uniform_coarse`: fixed coarse-resolution grid;
- `ffem`: adaptive FFEM map.

It reports P50/P95 total and map latency, active-cell count, topology changes and moving-point counts. Preserve the JSON output with the experiment. Record the machine, CPU, GPU, driver, Python/PyTorch versions, checkpoint hash, frame count and exact command beside any published chart.

**Important:** this script calls the core pipeline with deterministic generated frames. It is a reproducible algorithm/replay comparison, not a benchmark of the live CARLA transport path. Do not report its FPS or latency as live ROS 2/CARLA performance. The script does not itself report whole-process GPU memory.

If the checkpoint is unavailable, do not silently treat fallback/mock perception as trained-model inference. Check the startup output and ensure the selected backend is the intended checkpoint-backed backend before publishing results.

## 5. Run held-out SemanticPOSS evaluation

Download SemanticPOSS separately and follow its license/terms. Keep the dataset outside Git. Choose sequences that were not used for training or model selection.

```bash
python3 scripts/inspect_dataset.py --data-root /absolute/path/to/SemanticPOSS
python3 scripts/evaluate_segmentation.py \
  --data-root /absolute/path/to/SemanticPOSS \
  --sequences <held-out-sequence-ids> \
  --checkpoint models/checkpoints/semanticposs_range_model.pt \
  --output outputs/semanticposs_eval.json
```

The evaluator writes a confusion matrix, per-class IoU, mean IoU, precision, recall, overall accuracy and accuracy by range. Report the exact held-out sequence IDs, number of scans/points, class mapping, checkpoint hash and dataset version with the results. Never evaluate on training sequences and then call the result held-out performance.

## 6. Live ROS 2 / CARLA demonstration

The live path requires external dependencies that are not bundled in this repository: a compatible CARLA server, CARLA Python API, official CARLA ROS bridge, ROS 2 distribution, and a compatible checkpoint/runtime.

Use the full-stack launch and topic list in [FINAL_STACK.md](FINAL_STACK.md). When the mapper is publishing, start the local browser dashboard in a separate sourced ROS 2 terminal:

```bash
python3 scripts/live_dashboard.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` on the same machine. The dashboard subscribes to the live ROS 2 topics and serves a local browser view. It is not a cloud-hosted public demo.

The optional CARLA path follower is a demonstration controller only, not a safety-rated controller. Keep it inside the simulator.

## 7. Evidence publication checklist

Before adding numbers or a demo video to the portfolio, attach:
1. the raw JSON output (or a stable downloadable artifact);
2. exact command and configuration;
3. hardware/software environment;
4. dataset and held-out split, if evaluating accuracy;
5. checkpoint filename and SHA-256;
6. a short screen recording with its source clearly labeled (synthetic replay, CARLA simulation, or physical hardware);
7. limitations and any failed/omitted runs.

At the time this guide is added, the repository contains the evaluation and benchmark scripts, but no committed formal result JSON for the held-out SemanticPOSS or live CARLA experiments. The portfolio must continue to say **metrics pending** until those experiments have been run and their output files reviewed.
