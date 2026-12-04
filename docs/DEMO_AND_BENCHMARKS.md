# FFEM Demo and Reproducible Benchmark Guide

This guide separates **available demonstrations** from **experiments that still need a real dataset or target-hardware run**. Never present synthetic replay numbers as CARLA or real-sensor results.

## 1. Evidence available in the repository

| Evidence | Workflow | What it demonstrates | Limitation |
|---|---|---|---|
| Core replay | `scripts/run_replay.py` | Pipeline runs on deterministic synthetic LiDAR frames | Not real-sensor accuracy |
| Rerun recording | `scripts/run_replay.py --recording ...` | Frame-by-frame visual inspection | Not a live CARLA recording |
| Replay benchmark | `scripts/benchmark_replay.py` | Runtime and map-size comparison across three map modes on the same synthetic replay | Not live ROS 2/CARLA throughput |
| SemanticPOSS evaluator | `scripts/evaluate_segmentation.py` | Held-out semantic metrics when dataset and checkpoint are supplied | Results pending until actually run |
| ROS 2 / CARLA path | `ros2/` and `sim/carla/` | Integration path for point clouds, mapping, planning and visualization | Requires external simulator and ROS dependencies |
| Browser dashboard | `scripts/live_dashboard.py` + `dashboard/` | Local visualization of subscribed ROS 2 topics | Not publicly hosted |

## 2. Set up an isolated Python environment

From the repository root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run a headless smoke test:

```bash
python scripts/run_replay.py --frames 100 --no-rerun
python -m pytest tests/unit -q
```

The replay uses deterministic synthetic input. This verifies software execution; it is not a real-world accuracy benchmark.

## 3. Create a visual replay recording

Install optional visualization dependencies and create a Rerun recording:

```bash
python -m pip install -e ".[visual]"
mkdir -p outputs
python scripts/run_replay.py \
  --frames 300 \
  --open3d \
  --recording outputs/ffem_demo.rrd
```

Open `outputs/ffem_demo.rrd` in the Rerun Viewer. For a short portfolio screen recording, show:
- incoming LiDAR points;
- elevation and adaptive-cell views;
- moving points / tracks where present;
- map refinement over time;
- the risk-aware path if using the integrated ROS 2/CARLA setup.

Label a synthetic replay as **synthetic replay** in the video and caption. Do not imply that it came from a physical rover or a live CARLA run.

## 4. Reproduce the map/runtime comparison

Run the same deterministic replay for each mapping mode:

```bash
python scripts/benchmark_replay.py \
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

**Important:** `benchmark_replay.py` calls the core pipeline with deterministic generated frames. It is a reproducible algorithm/replay comparison, not a benchmark of the live CARLA transport path. Do not report its latency as live ROS 2/CARLA performance. The script does not itself report whole-process GPU memory.

If the checkpoint is unavailable, do not silently treat fallback/mock perception as trained-model inference. Check the startup output and ensure the intended checkpoint-backed backend was selected before publishing results.

## 5. Capture live ROS 2 runtime metrics

After the integrated mapper is running and publishing `/ffem_mapper/metrics`, collect a warm-up period followed by a fixed capture window:

```bash
python scripts/benchmark_live_ros.py \
  --topic /ffem_mapper/metrics \
  --warmup 10 \
  --duration 60 \
  --output outputs/live_ros_benchmark.json
```

This records per-frame total/map latency, active cells, topology changes, point counts, tracks, hierarchy nodes and planning-feedback changes. It also records the received metrics-message sample rate. It is a live runtime telemetry capture from the configured ROS 2 source, not an accuracy evaluation or a guaranteed sensor FPS measurement.

Run it while the intended CARLA or sensor stream and model backend are active. Save the launch command, CARLA/sensor version, map frame, input topic, checkpoint SHA-256 and host/GPU details with the JSON. The script records GPU model/driver when `nvidia-smi` is available, but not process-level GPU utilization or memory.

## 6. Run held-out SemanticPOSS evaluation

Download SemanticPOSS separately and follow its license/terms. Keep the dataset outside Git. First inspect available sequences and generate the split metadata:

```bash
python scripts/inspect_dataset.py \
  --data-root /absolute/path/to/SemanticPOSS \
  --write-splits
```

Choose sequence IDs that were not used for training or model selection, then run:

```bash
python scripts/evaluate_segmentation.py \
  --data-root /absolute/path/to/SemanticPOSS \
  --sequences 08 09 \
  --checkpoint models/checkpoints/semanticposs_range_model.pt \
  --output outputs/semanticposs_eval.json
```

The sequence IDs above are an example only. Replace them if they overlap with your training/validation split. The evaluator writes a confusion matrix, per-class IoU, mean IoU, precision, recall, overall accuracy and accuracy by range. Report the exact held-out sequence IDs, number of scans/points, class mapping, checkpoint hash and dataset version with the results. Never evaluate on training sequences and call the result held-out performance.

## 7. Live ROS 2 / CARLA demonstration

The live path requires external dependencies not bundled in this repository: a compatible CARLA server, CARLA Python API, official CARLA ROS bridge, ROS 2 distribution and compatible model runtime.

Use the full-stack launch and topic list in [FINAL_STACK.md](FINAL_STACK.md). When the mapper is publishing, start the local browser dashboard in a separate ROS 2-sourced terminal:

```bash
python scripts/live_dashboard.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` on the same machine. The dashboard subscribes to live ROS 2 topics and serves a local browser view. It is not a cloud-hosted public demo.

The optional CARLA path follower is a demonstration controller only, not a safety-rated controller. Keep it inside the simulator.

## 8. Evidence publication checklist

Before adding metrics or a demo video to the portfolio, attach:
1. raw JSON output (or a stable downloadable artifact);
2. exact command and configuration;
3. hardware/software environment;
4. dataset and held-out split, if evaluating accuracy;
5. checkpoint filename and SHA-256;
6. a short screen recording with its source clearly labeled (synthetic replay, CARLA simulation or physical hardware);
7. limitations and any failed/omitted runs.

At the time this guide is added, the repository contains evaluation and benchmark scripts, but no committed formal result JSON for held-out SemanticPOSS or live CARLA experiments. The portfolio must continue to say **metrics pending** until those experiments have been run and their output files reviewed.
