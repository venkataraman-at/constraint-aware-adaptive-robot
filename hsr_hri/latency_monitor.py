#!/usr/bin/env python3
"""
latency_monitor.py
------------------
Standalone ROS 2 node that measures HSR phase-change latencies per phase.

Subscribes to:
  /clinical_phase   (std_msgs/String)  — phase commands
  /hsr_timing       (std_msgs/String)  — JSON timing events from llm_convo.py

Measures per phase:
  SETUP:          setup_start → tts_start
  IMMOBILIZATION: immobilization_start (entry timestamp)
  BEAM_ON:        beam_on → hard_stop  (from hard_stop_log.jsonl)
  POST_BEAM:      post_beam → tts_start, post_beam → mic_open
  CONVERSATION:   llm_start → llm_end, speech_end → asr_result

Usage:
  ros2 run hsr_hri latency_monitor --cycles 10
"""

import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

LOG_DIR = Path(os.getenv("HSR_MEM_DIR", str(Path.home() / ".hsr_gpt_hri"))) / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


class LatencyMonitor(Node):
    def __init__(self, max_cycles: int, out_path: Path):
        super().__init__("latency_monitor")
        self.max_cycles = max_cycles
        self.out_path = out_path
        self._lock = threading.Lock()
        self._cycle: dict = {}
        self._cycles_done: int = 0
        self.records: list[dict] = []

        self.create_subscription(String, "/clinical_phase", self._on_phase, 10)
        self.create_subscription(String, "/hsr_timing",     self._on_timing, 10)

        self.get_logger().info(
            f"LatencyMonitor ready. Logging to: {self.out_path}"
            + (f" | max cycles: {max_cycles}" if max_cycles else " | unlimited")
        )

    def _on_phase(self, msg: String):
        phase = msg.data.strip()
        t = time.perf_counter()

        with self._lock:
            if phase == "SETUP":
                if self._cycle:
                    self._close_cycle()
                self._cycle = {
                    "cycle_n": self._cycles_done + 1,
                    "setup_start_t": t,
                }
                self.get_logger().info(f"[cycle {self._cycle['cycle_n']}] SETUP")

            elif phase == "IMMOBILIZATION":
                self._cycle["immobilization_start_t"] = t
                self.get_logger().info(f"[cycle {self._cycle.get('cycle_n','?')}] IMMOBILIZATION")

            elif phase == "BEAM_ON":
                self._cycle["beam_on_t"] = t
                self.get_logger().info(f"[cycle {self._cycle.get('cycle_n','?')}] BEAM_ON")

            elif phase == "POST_BEAM":
                self._cycle["post_beam_t"] = t
                self.get_logger().info(f"[cycle {self._cycle.get('cycle_n','?')}] POST_BEAM")

    def _on_timing(self, msg: String):
        t = time.perf_counter()
        try:
            data = json.loads(msg.data)
            event = data.get("event")
        except Exception as e:
            self.get_logger().warning(f"Bad /hsr_timing msg: {e}")
            return

        with self._lock:
            if event == "tts_start":
                if "post_beam_t" in self._cycle:
                    self._cycle["post_beam_tts_t"] = t
                elif "setup_start_t" in self._cycle:
                    self._cycle["setup_tts_t"] = t

            elif event == "mic_open":
                self._cycle["mic_open_t"] = t

            elif event == "llm_start":
                self._cycle["llm_start_t"] = t

            elif event == "llm_end":
                self._cycle["llm_end_t"] = t
                if "llm_start_t" in self._cycle:
                    lat = (t - self._cycle["llm_start_t"]) * 1000
                    self._cycle.setdefault("llm_latencies_ms", []).append(lat)
                    self.get_logger().info(f"  LLM latency: {lat:.1f} ms")

            elif event == "immobilization_stop":
                self._cycle["immobilization_stop_t"] = t
                if "immobilization_start_t" in self._cycle:
                    lat = (t - self._cycle["immobilization_start_t"]) * 1000
                    self._cycle["immobilization_latency_ms"] = lat
                    self.get_logger().info(f"  IMMOBILIZATION stop latency: {lat:.1f} ms")

            elif event == "speech_end":
                self._cycle["speech_end_t"] = t

            elif event == "asr_result":
                if "speech_end_t" in self._cycle:
                    lat = (t - self._cycle["speech_end_t"]) * 1000
                    self._cycle.setdefault("asr_latencies_ms", []).append(lat)
                    self.get_logger().info(f"  ASR latency: {lat:.1f} ms")

        self.get_logger().debug(f"timing event: {event}")

    def _close_cycle(self):
        c = self._cycle
        rec = {
            "cycle": c.get("cycle_n", -1),
            "ts": datetime.utcnow().isoformat() + "Z",
            "SETUP": {},
            "IMMOBILIZATION": {},
            "BEAM_ON": {},
            "POST_BEAM": {},
            "CONVERSATION": {},
        }

        # SETUP: time from phase received to robot speaking
        if "setup_start_t" in c and "setup_tts_t" in c and c.get("cycle_n", 1) > 1:
            rec["SETUP"]["tts_start_ms"] = (c["setup_tts_t"] - c["setup_start_t"]) * 1000

        # IMMOBILIZATION: time from SETUP to IMMOBILIZATION entry
        if "immobilization_latency_ms" in c:
            rec["IMMOBILIZATION"]["stop_latency_ms"] = c["immobilization_latency_ms"]

        # BEAM_ON: hard_stop merged from file by plotter
        if "beam_on_t" in c:
            rec["BEAM_ON"]["recorded"] = True

        # POST_BEAM
        if "post_beam_t" in c:
            if "post_beam_tts_t" in c:
                rec["POST_BEAM"]["tts_start_ms"] = (
                    c["post_beam_tts_t"] - c["post_beam_t"]
                ) * 1000
            if "mic_open_t" in c:
                rec["POST_BEAM"]["mic_open_ms"] = (
                    c["mic_open_t"] - c["post_beam_t"]
                ) * 1000

        # CONVERSATION
        if "llm_latencies_ms" in c:
            lats = c["llm_latencies_ms"]
            rec["CONVERSATION"]["llm_mean_ms"] = sum(lats) / len(lats)
            rec["CONVERSATION"]["llm_count"] = len(lats)

        if "asr_latencies_ms" in c:
            lats = c["asr_latencies_ms"]
            rec["CONVERSATION"]["asr_mean_ms"] = sum(lats) / len(lats)
            rec["CONVERSATION"]["asr_count"] = len(lats)

        self.records.append(rec)
        self._cycles_done += 1
        self._cycle = {}

        self.get_logger().info(f"[cycle {rec['cycle']}] closed")
        self._flush()

        if self.max_cycles and self._cycles_done >= self.max_cycles:
            self.get_logger().info(f"Reached {self.max_cycles} cycles. Done.")
            self._flush()
            rclpy.shutdown()

    def _flush(self):
        try:
            with open(self.out_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"recorded_at": datetime.utcnow().isoformat() + "Z",
                     "records": self.records},
                    f, indent=2
                )
        except Exception as e:
            self.get_logger().error(f"Failed to write log: {e}")


def main():
    parser = argparse.ArgumentParser(description="HSR per-phase latency monitor")
    parser.add_argument("--cycles", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else (
        LOG_DIR / f"latency_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )

    rclpy.init()
    node = LatencyMonitor(max_cycles=args.cycles, out_path=out_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n[LatencyMonitor] Ctrl+C — saving...")
    finally:
        if node._cycle:
            with node._lock:
                node._close_cycle()
        node._flush()
        print(f"[LatencyMonitor] Saved to: {out_path}")
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()