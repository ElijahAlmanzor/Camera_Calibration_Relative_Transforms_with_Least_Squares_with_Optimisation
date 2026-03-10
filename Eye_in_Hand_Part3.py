#!/usr/bin/env python3

"""
Eye-in-hand calibration pipeline - Part 3 (verification).

What this script does:
- Loads a previously estimated `hand_T_cam`.
- Continuously detects ChArUco board pose in camera frame.
- Composes `base_T_tag = base_T_hand @ hand_T_cam @ tag_T_cam`.
- Uses the first valid estimate as baseline and reports drift/error over time.

Interpretation:
- If calibration is good and detection is stable, estimated `base_T_tag` should
  remain nearly constant while you move the robot/camera around and keep the
  board static in the world.

This script is for validation and debugging, not for controlling the robot.
"""

import os

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R

from vision.eye_to_base_calibration_helper import convert_to_HTM, realsense_intrinsics


class EyeInHandPart3(Node):
    """Part 3: verification-only using saved hand_T_cam transform."""

    def __init__(self):
        super().__init__("eye_in_hand_part3")

        # `hand_T_cam` is loaded from disk at verification start.
        self.hand_T_cam = None
        # `base_T_hand` is live-updated from ROS callback.
        self.base_T_hand = None
        self.latest_control_frame_pose_msg = None

        self.setup_control_frame_pose_subscription()
        self.setup_cameras()

    def setup_control_frame_pose_subscription(self):
        """Subscribe to the robot pose source used during data collection."""
        self.create_subscription(
            PoseStamped,
            "/franka/control_frame/pose",
            self._control_frame_pose_cb,
            10,
        )
        self.get_logger().info("Subscribed to /franka/control_frame/pose")

    def _control_frame_pose_cb(self, msg: PoseStamped):
        # Cache latest message and matrix form for fast use in main loop.
        self.latest_control_frame_pose_msg = msg
        self.base_T_hand = self._pose_msg_to_matrix(msg)

    def _pose_msg_to_matrix(self, msg: PoseStamped):
        """Convert PoseStamped to 4x4 SE(3) with quaternion normalization."""
        p = msg.pose.position
        q = msg.pose.orientation
        q_xyzw = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
        q_norm = np.linalg.norm(q_xyzw)
        if q_norm < 1e-12:
            raise ValueError("Received near-zero quaternion from /franka/control_frame/pose")

        R_mat = R.from_quat(q_xyzw / q_norm).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_mat
        T[:3, 3] = [p.x, p.y, p.z]
        return T

    def setup_cameras(self):
        """
        Initialize RealSense camera streams and intrinsics/extrinsics.

        Update serial/resolution/fps for your specific hardware setup.
        """
        self.serial_D405 = str(218622270193)

        self.D405_pipeline = rs.pipeline()
        self.D405_config = rs.config()
        self.D405_config.enable_device(self.serial_D405)
        self.D405_config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        self.D405_config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)

        self.D405_profile = self.D405_pipeline.start(self.D405_config)

        self.D405_color_profile = self.D405_profile.get_stream(rs.stream.color)
        self.D405_depth_profile = self.D405_profile.get_stream(rs.stream.depth)

        self.D405_color_intrinsics = self.D405_color_profile.as_video_stream_profile().get_intrinsics()
        self.D405_color_intr, self.D405_dist_coeffs = realsense_intrinsics(self.D405_color_intrinsics)

        self.D405_depth_intr = self.D405_depth_profile.as_video_stream_profile().get_intrinsics()
        self.D405_depth_scale = self.D405_profile.get_device().first_depth_sensor().get_depth_scale()

        self.D405_extr_d2c = convert_to_HTM(self.D405_depth_profile.get_extrinsics_to(self.D405_color_profile))
        self.D405_extr_c2d = convert_to_HTM(self.D405_color_profile.get_extrinsics_to(self.D405_depth_profile))

        self.align_D405 = rs.align(rs.stream.color)
        self.get_logger().info("Camera is all set up")

    def detect_cam_pose_to_charuco_board(self, image, color_intr, dist_coeffs):
        """
        Detect ChArUco board and estimate `tag_T_cam` using solvePnP.

        Returns:
        - Transform matrix (or None when not reliable).
        - Annotated image for visualization.
        - 2D image points used for estimation.
        """
        if image is None:
            return None, None, None

        image_out = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Must match your printed board geometry and dictionary.
        squares_x, squares_y = 5, 7
        square_length = 0.04
        marker_length = 0.03
        min_charuco_corners = 15

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y),
            square_length,
            marker_length,
            aruco_dict,
        )
        detector_params = cv2.aruco.DetectorParameters()
        aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

        marker_corners, marker_ids, _ = aruco_detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) == 0:
            return None, image_out, None

        cv2.aruco.drawDetectedMarkers(image_out, marker_corners, marker_ids)
        ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board,
        )
        if ret is None or ret < min_charuco_corners or charuco_ids is None:
            # Not enough corners -> reject to avoid noisy pose estimates.
            return None, image_out, None

        cv2.aruco.drawDetectedCornersCharuco(image_out, charuco_corners, charuco_ids)

        all_obj_points = board.getChessboardCorners().astype(np.float32)
        object_points = all_obj_points[charuco_ids.flatten()]
        image_points = charuco_corners.reshape(-1, 2).astype(np.float32)

        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            color_intr,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None, image_out, None

        R_board_to_cam, _ = cv2.Rodrigues(rvec)
        T_board_to_cam = np.eye(4, dtype=np.float64)
        T_board_to_cam[:3, :3] = R_board_to_cam
        T_board_to_cam[:3, 3] = tvec.reshape(3)

        cv2.drawFrameAxes(
            image_out,
            color_intr,
            dist_coeffs,
            rvec,
            tvec,
            square_length * 2.0,
            2,
        )
        return T_board_to_cam, image_out, image_points

    def _invert_se3(self, T):
        """Inverse of rigid transform [R t; 0 1]."""
        Rm = T[:3, :3]
        t = T[:3, 3]
        Ti = np.eye(4, dtype=np.float64)
        Ti[:3, :3] = Rm.T
        Ti[:3, 3] = -Rm.T @ t
        return Ti

    def _rot_err_deg(self, Rm):
        """Angle magnitude (degrees) of a relative rotation matrix."""
        tr = float(np.clip((np.trace(Rm) - 1.0) / 2.0, -1.0, 1.0))
        return float(np.degrees(np.arccos(tr)))

    def _load_transform_matrix(self, transform_path, transform_key=None):
        """
        Load a 4x4 transform from .npy or .npz with helpful key fallbacks.

        This allows compatibility with several export styles.
        """
        if not os.path.exists(transform_path):
            raise FileNotFoundError(f"Transform file not found: {transform_path}")

        loaded = np.load(transform_path, allow_pickle=True)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if transform_key is not None:
                if transform_key not in loaded.files:
                    raise KeyError(f"Key '{transform_key}' not found in {transform_path}. Keys: {loaded.files}")
                T = loaded[transform_key]
            else:
                preferred = ["hand_T_cam", "T_cam_to_base", "transform", "T"]
                chosen = next((k for k in preferred if k in loaded.files), None)
                if chosen is None:
                    chosen = "arr_0" if "arr_0" in loaded.files else loaded.files[0]
                T = loaded[chosen]
                print(f"[Verification] Loaded key '{chosen}' from {transform_path}")
            loaded.close()
        else:
            T = loaded

        T = np.asarray(T, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"Expected 4x4 transform, got shape {T.shape} from {transform_path}")
        return T

    def verify_found_transforms(self, transform_path="calibration_outputs/hand_T_cam_cameye_opencv.npy", transform_key=None):
        """
        Live verification loop.

        Procedure:
        1) Load hand_T_cam once.
        2) Detect tag pose and compose base_T_tag every valid frame.
        3) Keep first valid base_T_tag as baseline.
        4) Track translation/rotation error of current estimate vs baseline.
        """
        if self.hand_T_cam is None:
            self.hand_T_cam = self._load_transform_matrix(transform_path, transform_key=transform_key)
            print(f"[Verification] Loaded hand_T_cam from: {transform_path}")
            print(self.hand_T_cam)

        baseline_base_T_tag = None
        pos_errors_mm = []
        rot_errors_deg = []
        last_display_image = None
        print("\n[Verification] Move camera/robot and track error vs first detected tag pose. Press ESC to stop.")

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.0)
            frames_D405 = self.D405_pipeline.wait_for_frames()
            aligned_frames_D405 = self.align_D405.process(frames_D405)
            color_frame_D405 = aligned_frames_D405.get_color_frame()

            if not color_frame_D405:
                continue

            color_image_D405 = np.asanyarray(color_frame_D405.get_data())

            try:
                T_tag_to_cam, tagged_image, image_points = self.detect_cam_pose_to_charuco_board(
                    color_image_D405,
                    color_intr=self.D405_color_intr,
                    dist_coeffs=self.D405_dist_coeffs,
                )

                if image_points is None or T_tag_to_cam is None or self.base_T_hand is None:
                    # Missing one required piece: keep UI alive and continue.
                    display_image = last_display_image if last_display_image is not None else color_image_D405
                    cv2.imshow("Detected Tags", display_image)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        break
                    continue

                # Predicted board pose in base frame from current chain.
                base_T_tag = self.base_T_hand @ self.hand_T_cam @ T_tag_to_cam
                if baseline_base_T_tag is None:
                    baseline_base_T_tag = base_T_tag.copy()
                    print("[Verification] Baseline pose captured from first valid estimate")
                else:
                    # Error against baseline should stay small for a good calibration.
                    dT = self._invert_se3(baseline_base_T_tag) @ base_T_tag
                    pos_err_mm = float(np.linalg.norm(dT[:3, 3]) * 1000.0)
                    rot_err_deg = self._rot_err_deg(dT[:3, :3])
                    pos_errors_mm.append(pos_err_mm)
                    rot_errors_deg.append(rot_err_deg)

                    if len(pos_errors_mm) % 10 == 0:
                        # Throttled summary avoids spamming every frame.
                        print(
                            f"[Verification] N={len(pos_errors_mm)} | "
                            f"pos mean={np.mean(pos_errors_mm):.3f} mm, std={np.std(pos_errors_mm):.3f} mm, latest={pos_err_mm:.3f} mm | "
                            f"rot mean={np.mean(rot_errors_deg):.4f} deg, std={np.std(rot_errors_deg):.4f} deg, latest={rot_err_deg:.4f} deg"
                        )

                last_display_image = tagged_image if tagged_image is not None else color_image_D405
                cv2.imshow("Detected Tags", last_display_image)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break

            except Exception as e:
                # Keep loop resilient during transient camera/detection exceptions.
                print("[ERROR]", e)
                display_image = last_display_image if last_display_image is not None else color_image_D405
                cv2.imshow("Detected Tags", display_image)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break

        cv2.destroyAllWindows()
        if len(pos_errors_mm) > 0:
            # Final summary gives quick "pass/fail-ish" intuition for calibration quality.
            print(
                f"[Verification Summary] samples={len(pos_errors_mm)} | "
                f"pos mean={np.mean(pos_errors_mm):.3f} mm, median={np.median(pos_errors_mm):.3f} mm, max={np.max(pos_errors_mm):.3f} mm | "
                f"rot mean={np.mean(rot_errors_deg):.4f} deg, median={np.median(rot_errors_deg):.4f} deg, max={np.max(rot_errors_deg):.4f} deg"
            )
        else:
            print("[Verification Summary] No valid samples were accumulated.")



def main(args=None):
    """ROS2 entry point."""
    rclpy.init(args=args)
    node = None
    try:
        node = EyeInHandPart3()
        node.verify_found_transforms()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
