# Relative Transform Method (Eye-in-Hand Calibration Reference)

## Disclaimer (Important)
This repository is **not plug-and-play** for another lab setup.
It is meant as a **reference implementation** that you can learn from and adapt.

You will need to modify it for your own environment, including:
- camera hardware and serial numbers
- camera intrinsics/distortion handling
- robot pose source/topic and pose-frame definition
- ChArUco board geometry/dictionary/units
- frame-direction conventions used in calibration (`A X = X B` setup)

Without adapting these items, calibration results will likely be wrong.

## What This Repo Contains
- `Eye_in_Hand_Part1.py`
  Collects synchronized camera and robot poses.
- `Eye_in_Hand_Part2.py`
  Solves hand-eye calibration (`hand_T_cam`) using brute-force convention search plus least-squares.
- `Eye_in_Hand_Part3.py`
  Verifies a saved transform by checking stability of estimated board pose in the base frame.

## Recommended Workflow
1. Run Part 1 to collect pose pairs over diverse robot motions.
2. Run Part 2 to compute and save `hand_T_cam`.
3. Run Part 3 to verify calibration quality (position/rotation drift statistics).

## What Must Be Adapted Before Use
- Camera setup in `Eye_in_Hand_Part1.py` and `Eye_in_Hand_Part3.py`
  - `self.serial_D405`
  - stream resolution/FPS
  - RealSense model-specific assumptions
- Robot pose input
  - ROS topic path (`/franka/control_frame/pose`)
  - whether this pose is actually `base_T_hand` in your stack
  - timestamp synchronization approach if needed
- ChArUco configuration
  - `squares_x`, `squares_y`
  - `square_length`, `marker_length`
  - ArUco dictionary type
- Transform conventions in Part 2
  - whether your stored poses are `B_T_E` vs `E_T_B`
  - whether camera detections are `C_T_M` vs `M_T_C`
  - plausibility threshold `max_hand_to_cam_translation_m`

## Data and Outputs
- Input/collection folder (default): `./new_calib_data`
- Per-sample files: `./new_calib_data/individual_cameye/*.npy`
- Calibration outputs:
  - `calibration_outputs/hand_T_cam_cameye_opencv.npy`
  - `calibration_outputs/axxb_all_trials_cameye.json`

## Runtime Controls
- Part 1:
  - `Space`: capture and store one fused sample
  - `Esc`: stop and save session snapshot
- Part 3:
  - `Esc`: stop verification loop

## Dependencies (High Level)
- Python 3
- OpenCV with ArUco support
- NumPy / SciPy
- ROS 2 (`rclpy`, `geometry_msgs`)
- Intel RealSense SDK (`pyrealsense2`)


