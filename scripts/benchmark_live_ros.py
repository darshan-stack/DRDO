#!/usr/bin/env python3
"""Collect runtime metrics from a running FFEM ROS 2 node.

This measures the live mapper's published per-frame metrics. It does not
measure semantic accuracy; that requires the held-out dataset evaluator.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

METRIC_NAMES = (
    "total_ms",
    "map_ms",
    "active_cells",
    "topology_changes",
    "points",
    "moving_points",
    "tracks",
    "hierarchy_nodes",
    "planning_feedback_changes",
)


def gpu_info() -> list[str]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (subprocess.SubprocessError, OSError):
        return []


class MetricsCollector(Node):
    def __init__(self, topic: str, warmup_s: float, duration_s: float):
        super().__init__("ffem_live_benchmark")
        self.topic = topic
        self.started = time.monotonic()
        self.capture_starts = self.started + warmup_s
        self.finishes = self.capture_starts + duration_s
        self.rows: list[tuple[float, list[float]]] = []
        self.invalid_messages = 0
        self.done = False
        self.create_subscription(Float32MultiArray, topic, self.on_metrics, 50)
        self.create_timer(0.1, self.check_deadline)
        self.get_logger().info(
            f"Warm-up {warmup_s:.1f}s, then collecting for {duration_s:.1f}s from {topic}"
        )

    def on_metrics(self, msg: Float32MultiArray) -> None:
        now = time.monotonic()
        if now < self.capture_starts or now > self.finishes:
            return
        if len(msg.data) < len(METRIC_NAMES):
            self.invalid_messages += 1
            return
        values = [float(value) for value in msg.data[: len(METRIC_NAMES)]]
        if not all(np.isfinite(values)):
            self.invalid_messages += 1
            return
        self.rows.append((now, values))

    def check_deadline(self) -> None:
        if time.monotonic() >= self.finishes:
            self.done = True


def summarize(rows: list[tuple[float, list[float]]]) -> dict:
    values = np.asarray([row[1] for row in rows], dtype=np.float64)
    times = np.asarray([row[0] for row in rows], dtype=np.float64)
    result: dict[str, float | int] = {"sample_count": int(len(values))}
    if len(values) > 1 and times[-1] > times[0]:
        result["metrics_sample_rate_hz"] = float((len(values) - 1) / (times[-1] - times[0]))
    else:
        result["metrics_sample_rate_hz"] = 0.0

    for index, name in enumerate(METRIC_NAMES):
        column = values[:, index]
        result[f"{name}_mean"] = float(np.mean(column))
        result[f"{name}_p50"] = float(np.percentile(column, 50))
        result[f"{name}_p95"] = float(np.percentile(column, 95))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/ffem_mapper/metrics")
    parser.add_argument("--warmup", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--output", default="outputs/live_ros_benchmark.json")
    args = parser.parse_args()
    if args.warmup < 0 or args.duration <= 0:
        parser.error("--warmup must be >= 0 and --duration must be > 0")

    rclpy.init()
    node = MetricsCollector(args.topic, args.warmup, args.duration)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.get_logger().warning("Interrupted; saving samples collected so far")
    finally:
        rclpy.shutdown()

    report = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": "live ROS 2 FFEM metrics topic",
            "topic": args.topic,
            "warmup_seconds": args.warmup,
            "requested_capture_seconds": args.duration,
            "python": sys.version,
            "platform": platform.platform(),
            "ros_distro": os.environ.get("ROS_DISTRO", "unknown"),
            "gpu": gpu_info(),
            "invalid_messages": node.invalid_messages,
            "metric_fields": list(METRIC_NAMES),
        },
        "results": summarize(node.rows) if node.rows else {"sample_count": 0},
        "limitations": [
            "This is a runtime telemetry capture, not a semantic-accuracy evaluation.",
            "The reported sample rate is the rate of received mapper metric messages, not a sensor FPS guarantee.",
            "Record simulator/sensor version, launch parameters, dataset, checkpoint SHA-256 and host details separately.",
            "GPU data lists detected device model and driver only; it is not whole-process GPU utilization or memory usage.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved live benchmark: {output}")
    node.destroy_node()


if __name__ == "__main__":
    main()
