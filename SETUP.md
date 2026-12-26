# Setup

## Environment
- Ubuntu 22.04 LTS
- ROS 2 Humble
- Python 3.10

## Install
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

espeak must be installed for TTS:
```bash
sudo apt install espeak
```

## Hardware
Toyota Human Support Robot (HSR): 5-DOF telescoping arm, 2-DOF pan-tilt head,
omnidirectional base, RGB-D sensing, microphone array.

## ROS 2 interface

| Topic / Action | Type | Direction |
|---|---|---|
| `/clinical_phase` | `std_msgs/String` | sub |
| `/safety_lock` | `std_msgs/Bool` | sub |
| `/hsr_timing` | `std_msgs/String` (JSON) | pub |
| `/cmd_vel` | `geometry_msgs/Twist` | pub |
| `/head_controller` | `FollowJointTrajectory` | action client |
| `/arm_controller` | `FollowJointTrajectory` | action client |
