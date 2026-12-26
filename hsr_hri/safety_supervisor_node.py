#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
import time

class SafetySupervisor(Node):

    def __init__(self):
        super().__init__('safety_supervisor')

        self.phase = "SETUP"
        self.safe_lock = False

        self.sub = self.create_subscription(
            String,
            '/clinical_phase',
            self.phase_callback,
            10
        )

        self.base_pub = self.create_publisher(Twist, '/omni_base_controller/cmd_vel', 10)
        from std_msgs.msg import Bool
        self.lock_pub = self.create_publisher(Bool, "/safety_lock", 10)

        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_trajectory_controller/follow_joint_trajectory'
        )

        self.head_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/head_trajectory_controller/follow_joint_trajectory'
        )

        self.get_logger().info("Safety Supervisor Ready.")

    def phase_callback(self, msg):
        new_phase = msg.data

        if new_phase == self.phase:
            return

        self.phase = new_phase
        self.get_logger().info(f"Phase updated: {self.phase}")

        if self.phase == "BEAM_ON":
            self.safe_lock = True

            from std_msgs.msg import Bool
            msg = Bool()
            msg.data = True
            self.lock_pub.publish(msg)

            self._hard_stop()

        elif self.phase in ["SETUP", "IMMOBILIZATION", "POST_BEAM"]:
            self.safe_lock = False

            from std_msgs.msg import Bool
            msg = Bool()
            msg.data = False
            self.lock_pub.publish(msg)

    def _hard_stop(self):
        t_start = time.perf_counter()

        self.safe_lock = True

        # Stop base
        zero_twist = Twist()
        self.base_pub.publish(zero_twist)

        # Arm/head cancellation handled by behavior node
        pass

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        self.get_logger().warn(
            f"HARD STOP EXECUTED. Latency: {latency_ms:.2f} ms"
        )

def main():
    rclpy.init()
    node = SafetySupervisor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()