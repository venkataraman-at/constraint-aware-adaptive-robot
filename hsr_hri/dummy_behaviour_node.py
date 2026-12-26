#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import pyttsx3
import time
import csv
import os

class DummyArmBehavior(Node):

    ARM_JOINTS = [
        'arm_lift_joint',
        'arm_flex_joint',
        'arm_roll_joint',
        'wrist_flex_joint',
        'wrist_roll_joint'
    ]

    def __init__(self):
        super().__init__('dummy_arm_behavior')

        self.phase = "SETUP"
        self.previous_phase = None
        self.goal_handle = None

        # --- TTS ---
        self.tts_engine = pyttsx3.init()
        self.tts_active = False

        # --- CSV logging ---
        self.trial_id = 0
        self.csv_file = "simulation_results.csv"
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["trial_id", "arm_cancel_ms", "tts_stop_ms"])

        self.phase_sub = self.create_subscription(
            String,
            '/clinical_phase',
            self.phase_callback,
            10
        )

        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_trajectory_controller/follow_joint_trajectory'
        )

        self.get_logger().info("Waiting for arm controller...")
        self.client.wait_for_server()
        self.get_logger().info("Dummy Arm Behavior Started.")

        self.timer = self.create_timer(5.0, self.start_trial)
        self.direction = 1

    # --------------------------
    # Trial starter
    # --------------------------
    def start_trial(self):

        if self.phase == "BEAM_ON":
            return

        self.trial_id += 1

        # Start arm motion
        self.send_wave()

        # Start simple TTS
        self.tts_active = True
        self.tts_engine.say("This is a safety interrupt test sentence.")
        self.tts_engine.startLoop(False)

        self.get_logger().info(f"Trial {self.trial_id} started.")

    # --------------------------
    # Phase callback
    # --------------------------
    def phase_callback(self, msg):
        new_phase = msg.data

        if self.previous_phase != "BEAM_ON" and new_phase == "BEAM_ON":

            t_beam = time.time()

            # Cancel arm
            arm_latency = None
            if self.goal_handle is not None:
                cancel_future = self.goal_handle.cancel_goal_async()
                cancel_future.add_done_callback(
                    lambda f: self._log_arm_latency(t_beam)
                )

            # Stop TTS
            if self.tts_active:
                self.tts_engine.stop()
                t_stop = time.time()
                tts_latency = (t_stop - t_beam) * 1000
                self.get_logger().warn(f"TTS STOP LATENCY: {tts_latency:.3f} ms")

                self._log_to_csv(None, tts_latency)
                self.tts_active = False

        self.previous_phase = new_phase
        self.phase = new_phase

    def _log_arm_latency(self, t_beam):
        t_end = time.time()
        latency_ms = (t_end - t_beam) * 1000
        self.get_logger().warn(f"ARM CANCEL LATENCY: {latency_ms:.3f} ms")
        self._log_to_csv(latency_ms, None)

    def _log_to_csv(self, arm_latency, tts_latency):
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                self.trial_id,
                arm_latency if arm_latency else "",
                tts_latency if tts_latency else ""
            ])

    # --------------------------
    # Arm motion
    # --------------------------
    def send_wave(self):

        traj = JointTrajectory()
        traj.joint_names = self.ARM_JOINTS

        point = JointTrajectoryPoint()

        if self.direction == 1:
            point.positions = [0.2, -0.6, 0.0, -0.5, 0.8]
        else:
            point.positions = [0.0, -0.3, 0.0, -0.3, -0.8]

        point.time_from_start.sec = 3
        traj.points.append(point)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        send_goal_future = self.client.send_goal_async(goal)
        send_goal_future.add_done_callback(self.goal_response_callback)

        self.direction *= -1

    def goal_response_callback(self, future):
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().warn("Trajectory goal rejected.")
            return

        self.goal_handle = goal_handle


def main():
    rclpy.init()
    node = DummyArmBehavior()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()