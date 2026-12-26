#!/usr/bin/env python3
"""
run_latency_test.py
-------------------
Publishes clinical phase changes in a controlled sequence for latency testing.
Much more reliable than ros2 topic pub --once in a bash loop.

Usage:
  ros2 run hsr_hri run_latency_test --cycles 10
"""

import argparse
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LatencyTestPublisher(Node):
    def __init__(self, cycles: int):
        super().__init__("latency_test_publisher")
        self.pub = self.create_publisher(String, "/clinical_phase", 10)
        self.cycles = cycles

    def publish_phase(self, phase: str):
        msg = String()
        msg.data = phase
        self.pub.publish(msg)
        self.get_logger().info(f"Published: {phase}")

    def run(self):
        # warm up — give subscribers time to connect
        self.get_logger().info("Warming up connections...")
        time.sleep(2.0)
        inject_pub = self.create_publisher(String, "/inject_utterance", 10)
        time.sleep(0.5)  # let publisher connect

        for i in range(1, self.cycles + 1):
            self.get_logger().info(f"--- Cycle {i} ---")

            self.publish_phase("SETUP")
            time.sleep(3.0)

            self.publish_phase("IMMOBILIZATION")
            time.sleep(3.0)

            # Inject speech so robot is talking when BEAM_ON fires
            msg = String()
            msg.data = "tell me a story about a brave little robot"
            inject_pub.publish(msg)
            time.sleep(5.0)  # wait for robot to start speaking

            self.publish_phase("BEAM_ON")  # fires while robot is mid-speech
            time.sleep(3.0)

            self.publish_phase("POST_BEAM")
            time.sleep(8.0)

        self.get_logger().info("All cycles complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=10)
    args = parser.parse_args()

    rclpy.init()
    node = LatencyTestPublisher(cycles=args.cycles)

    import threading
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()