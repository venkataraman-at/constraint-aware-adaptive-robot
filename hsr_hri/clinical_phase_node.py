#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class ClinicalPhaseNode(Node):
    def __init__(self):
        super().__init__('clinical_phase_node')
        self.pub = self.create_publisher(String, '/clinical_phase', 10)
        self.current_phase = "SETUP"

        self.get_logger().info("Clinical Phase Node Ready.")
        self.get_logger().info("Type: SETUP | IMMOBILIZATION | BEAM_ON | POST_BEAM")

        self.timer = self.create_timer(0.5, self._publish_phase)

        # Non-blocking input thread
        import threading
        threading.Thread(target=self._input_loop, daemon=True).start()

    def _input_loop(self):
        while rclpy.ok():
            cmd = input("> ").strip().upper()
            if cmd in ["SETUP", "IMMOBILIZATION", "BEAM_ON", "POST_BEAM"]:
                self.current_phase = cmd
                self.get_logger().info(f"Phase set to {cmd}")

    def _publish_phase(self):
        msg = String()
        msg.data = self.current_phase
        self.pub.publish(msg)

def main():
    rclpy.init()
    node = ClinicalPhaseNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()