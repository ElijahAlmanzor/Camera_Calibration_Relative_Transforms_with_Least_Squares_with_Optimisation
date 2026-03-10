#!/usr/bin/env python3

"""
Eye-in-hand calibration pipeline - Part 1 (data collection).

What this script does:
- Subscribes to robot end-effector/control-frame pose from ROS2.
- Streams RealSense D405 color/depth data.
- Detects a ChArUco board in camera images and estimates tag_T_cam.
- Saves synchronized camera/robot pose pairs for downstream AX=XB solving.

Important conventions used in this file:
- `base_T_hand`: transform from robot hand/control-frame to robot base.
- `tag_T_cam`: transform from ChArUco board ("tag"/marker frame) to camera.
- All transforms are 4x4 homogeneous matrices in meters.

This script is meant as a reference implementation. Real deployments typically
need camera serial updates, topic-name updates, board-geometry updates, and
possibly a different robot pose source.
"""

import os
import json

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R

from vision.eye_to_base_calibration_helper import convert_to_HTM, realsense_intrinsics


class EyeInHandPart1(Node):
    """Part 1: collect synchronized camera and robot poses."""

    def __init__(self):
        super().__init__("eye_in_hand_part1")

        # Latest robot pose state, updated asynchronously by ROS callback.
        self.base_T_hand = None
        self.latest_control_frame_pose_msg = None

        # Storage layout:
        # - `data_dir` stores per-session dictionary snapshots.
        # - `individual_dir` stores one pose pair per file (easier resume/debug).
        self.data_dir = "./new_calib_data"
        self.individual_dir = os.path.join(self.data_dir, "individual_cameye")
        self.camera_poses = {}  # key=index (int) -> T_tag_in_cam
        self.robot_poses = {}   # key=index (int) -> T_hand_in_base (from /franka/control_frame/pose)
        self.next_pose_index = 1

        self.setup_control_frame_pose_subscription()
        self.setup_cameras()
        self._init_resume_state()

    def setup_control_frame_pose_subscription(self):
        """Subscribe once; callback keeps the latest robot pose cached."""
        self.create_subscription(
            PoseStamped,
            "/franka/control_frame/pose",
            self._control_frame_pose_cb,
            10,
        )
        self.get_logger().info("Subscribed to /franka/control_frame/pose")

    def _control_frame_pose_cb(self, msg: PoseStamped):
        # Keep both raw msg and matrix form. Raw msg can help debugging timestamps.
        self.latest_control_frame_pose_msg = msg
        self.base_T_hand = self._pose_msg_to_matrix(msg)

    def _pose_msg_to_matrix(self, msg: PoseStamped):
        """Convert ROS PoseStamped into a numerically safe 4x4 SE(3) matrix."""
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

    def detect_cam_pose_to_charuco_board(self, image, color_intr, dist_coeffs):
        """
        Detect ChArUco board and estimate `tag_T_cam` via solvePnP.

        Returns:
        - T_board_to_cam (4x4) or None if detection is not reliable.
        - Annotated image for operator feedback.
        - 2D image points used in PnP (or None if unavailable).
        """
        if image is None:
            return None, None, None

        image_out = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Board definition must match your printed target exactly.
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
            # No tags found: caller can keep streaming and try next frame.
            return None, image_out, None

        cv2.aruco.drawDetectedMarkers(image_out, marker_corners, marker_ids)
        ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board,
        )
        if ret is None or ret < min_charuco_corners or charuco_ids is None:
            # Too few correspondences leads to unstable PnP; reject sample.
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
            # solvePnP can fail when geometry is near-degenerate or noisy.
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

    def setup_cameras(self):
        """
        Initialize RealSense streams and cache calibration/extrinsic metadata.

        Note: Serial number, resolution, and FPS are hardware/lab specific.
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

    def _next_pose_session_index(self, data_dir):
        """Find next session index for snapshot dictionaries in `data_dir`."""
        prefixes = ["tag_T_cam_cameye_", "camera_poses_cameye_"]
        suffix = ".npy"
        existing = []
        if os.path.isdir(data_dir):
            for name in os.listdir(data_dir):
                for prefix in prefixes:
                    if name.startswith(prefix) and name.endswith(suffix):
                        idx_str = name[len(prefix):-len(suffix)]
                        if idx_str.isdigit():
                            existing.append(int(idx_str))
                        break
        return (max(existing) + 1) if existing else 1

    def _parse_indexed_filename(self, name, prefix, suffix):
        """Parse integer index from known filename pattern, else return None."""
        if not (name.startswith(prefix) and name.endswith(suffix)):
            return None
        idx_str = name[len(prefix):-len(suffix)]
        if idx_str.isdigit():
            return int(idx_str)
        return None

    def _next_individual_pose_index(self):
        """
        Resume-safe index selection for one-file-per-pose storage.

        Scans both old and new naming conventions to avoid accidental overwrite.
        """
        cam_prefixes = ["tag_T_cam_cameye_", "camera_pose_cameye_"]
        rob_prefixes = ["base_T_hand_cameye_", "robot_pose_cameye_"]
        suffix = ".npy"
        indices = []

        if os.path.isdir(self.individual_dir):
            for name in os.listdir(self.individual_dir):
                idx = None
                for prefix in cam_prefixes + rob_prefixes:
                    idx = self._parse_indexed_filename(name, prefix, suffix)
                    if idx is not None:
                        break
                if idx is not None:
                    indices.append(idx)
        return (max(indices) + 1) if indices else 1

    def _load_existing_individual_poses(self):
        """
        Load previously saved indexed pose pairs into memory.

        This lets the operator stop/restart collection without losing prior data.
        """
        cam_prefix_new = "tag_T_cam_cameye_"
        rob_prefix_new = "base_T_hand_cameye_"
        cam_prefix_old = "camera_pose_cameye_"
        rob_prefix_old = "robot_pose_cameye_"
        suffix = ".npy"

        loaded = 0
        if not os.path.isdir(self.individual_dir):
            return loaded

        cam_indices = set()
        rob_indices = set()
        for name in os.listdir(self.individual_dir):
            idx = self._parse_indexed_filename(name, cam_prefix_new, suffix)
            if idx is None:
                idx = self._parse_indexed_filename(name, cam_prefix_old, suffix)
            if idx is not None:
                cam_indices.add(idx)
                continue
            idx = self._parse_indexed_filename(name, rob_prefix_new, suffix)
            if idx is None:
                idx = self._parse_indexed_filename(name, rob_prefix_old, suffix)
            if idx is not None:
                rob_indices.add(idx)

        for idx in sorted(cam_indices & rob_indices):
            cam_path_new = os.path.join(self.individual_dir, f"{cam_prefix_new}{idx:06d}{suffix}")
            rob_path_new = os.path.join(self.individual_dir, f"{rob_prefix_new}{idx:06d}{suffix}")
            cam_path_old = os.path.join(self.individual_dir, f"{cam_prefix_old}{idx:06d}{suffix}")
            rob_path_old = os.path.join(self.individual_dir, f"{rob_prefix_old}{idx:06d}{suffix}")
            cam_path = cam_path_new if os.path.exists(cam_path_new) else cam_path_old
            rob_path = rob_path_new if os.path.exists(rob_path_new) else rob_path_old
            try:
                self.camera_poses[idx] = np.asarray(np.load(cam_path), dtype=np.float64)
                self.robot_poses[idx] = np.asarray(np.load(rob_path), dtype=np.float64)
                loaded += 1
            except Exception as e:
                print(f"[WARN] Failed to load indexed pose {idx:06d}: {e}")
        return loaded

    def _save_individual_pose_pair(self, index, cam_pose, robot_pose):
        """Persist one synchronized camera/robot pair plus tiny JSON metadata."""
        cam_path = os.path.join(self.individual_dir, f"tag_T_cam_cameye_{index:06d}.npy")
        rob_path = os.path.join(self.individual_dir, f"base_T_hand_cameye_{index:06d}.npy")
        meta_path = os.path.join(self.individual_dir, f"pose_meta_cameye_{index:06d}.json")

        np.save(cam_path, cam_pose)
        np.save(rob_path, robot_pose)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"index": int(index)}, f, indent=2)

        print(f"[INFO] Saved indexed pose pair {index:06d}")

    def _average_rotations(self, rotation_mats):
        """
        Average rotations by quaternion mean with sign alignment.

        Quaternion signs are ambiguous (q and -q represent same rotation), so
        signs are aligned to a reference before averaging.
        """
        quats = []
        ref_q = None
        for Rm in rotation_mats:
            q = R.from_matrix(Rm).as_quat()  # x, y, z, w
            if ref_q is None:
                ref_q = q
            elif np.dot(q, ref_q) < 0.0:
                q = -q
            quats.append(q)

        q_avg = np.mean(np.asarray(quats, dtype=np.float64), axis=0)
        q_norm = np.linalg.norm(q_avg)
        if q_norm < 1e-12:
            raise ValueError("Failed to average quaternions: near-zero norm")
        return R.from_quat(q_avg / q_norm).as_matrix()

    def _quat_angle_deg(self, q1, q2):
        """Small helper for quaternion angular distance in degrees."""
        dot = float(np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0))
        return float(np.degrees(2.0 * np.arccos(dot)))

    def _robust_rotation_inlier_indices(self, rotation_mats):
        """
        Robustly select rotation inliers using median/MAD thresholding.

        This suppresses occasional bad tag detections before pose fusion.
        """
        n = len(rotation_mats)
        if n <= 2:
            return np.arange(n, dtype=int)

        quats = []
        ref_q = None
        for Rm in rotation_mats:
            q = R.from_matrix(Rm).as_quat()
            if ref_q is None:
                ref_q = q
            elif np.dot(q, ref_q) < 0.0:
                q = -q
            quats.append(q)
        quats = np.asarray(quats, dtype=np.float64)

        q_seed = np.mean(quats, axis=0)
        q_seed_norm = np.linalg.norm(q_seed)
        if q_seed_norm < 1e-12:
            return np.arange(n, dtype=int)
        q_seed /= q_seed_norm

        ang = np.asarray([self._quat_angle_deg(q, q_seed) for q in quats], dtype=np.float64)
        med = float(np.median(ang))
        mad = float(np.median(np.abs(ang - med)))
        sigma = 1.4826 * mad
        thresh = max(2.0, med + 3.0 * sigma)
        inliers = np.where(ang <= thresh)[0]

        min_keep = max(2, n // 2)
        if len(inliers) < min_keep:
            inliers = np.argsort(ang)[:min_keep]
        return np.asarray(inliers, dtype=int)

    def _fuse_transforms(self, transforms):
        """
        Fuse multiple SE(3) estimates into one robust estimate.

        Strategy:
        - Rotation: robust inlier selection + quaternion average.
        - Translation: component-wise median on inlier set.
        """
        if len(transforms) == 1:
            return transforms[0].copy()

        R_list = [T[:3, :3] for T in transforms]
        t_list = [T[:3, 3] for T in transforms]

        rot_inliers = self._robust_rotation_inlier_indices(R_list)
        R_inlier_list = [R_list[i] for i in rot_inliers]
        t_inlier = np.asarray([t_list[i] for i in rot_inliers], dtype=np.float64)

        R_avg = self._average_rotations(R_inlier_list)
        t_avg = np.median(t_inlier, axis=0)

        T_avg = np.eye(4, dtype=np.float64)
        T_avg[:3, :3] = R_avg
        T_avg[:3, 3] = t_avg
        return T_avg

    def _draw_capture_status(self, image, total_saved, current_used, current_target):
        """Overlay capture counters for operator confidence while sampling."""
        if image is None:
            return image
        out = image.copy()
        cv2.putText(
            out,
            f"Total saved: {total_saved}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return out

    def _capture_fused_pose_pair(self, first_color_image, total_saved, target_samples=3, max_extra_frames=40):
        """
        Capture several short-horizon samples and fuse into one stored pair.

        Why fuse? A single frame can be noisy; fusing a few nearby samples
        usually improves repeatability with minimal extra operator effort.
        """
        camera_samples = []
        robot_samples = []
        last_tagged = first_color_image

        def try_add_sample(color_image):
            # Attempt one synchronized measurement from current camera frame
            # and latest available robot pose cache.
            nonlocal last_tagged
            pose, tagged_image, _ = self.detect_cam_pose_to_charuco_board(
                color_image,
                color_intr=self.D405_color_intr,
                dist_coeffs=self.D405_dist_coeffs,
            )
            last_tagged = tagged_image if tagged_image is not None else color_image

            if pose is None or self.base_T_hand is None:
                return False

            # `.copy()` prevents later callback updates from mutating saved sample.
            camera_samples.append(pose)
            robot_samples.append(self.base_T_hand.copy())
            return True

        rclpy.spin_once(self, timeout_sec=0.0)
        try_add_sample(first_color_image)

        extra = 0
        while rclpy.ok() and len(camera_samples) < target_samples and extra < max_extra_frames:
            rclpy.spin_once(self, timeout_sec=0.0)
            frames_D405 = self.D405_pipeline.wait_for_frames()
            aligned_frames_D405 = self.align_D405.process(frames_D405)
            color_frame_D405 = aligned_frames_D405.get_color_frame()
            if not color_frame_D405:
                extra += 1
                continue

            color_image_D405 = np.asanyarray(color_frame_D405.get_data())
            try_add_sample(color_image_D405)
            status_img = self._draw_capture_status(
                last_tagged, total_saved=total_saved, current_used=len(camera_samples), current_target=target_samples
            )
            cv2.imshow("Detected Tags", status_img)
            cv2.waitKey(1)
            extra += 1

        if len(camera_samples) == 0:
            # Nothing valid captured; caller should skip storing data.
            status_img = self._draw_capture_status(
                last_tagged, total_saved=total_saved, current_used=0, current_target=target_samples
            )
            return None, None, status_img, 0

        fused_camera = self._fuse_transforms(camera_samples)
        fused_robot = self._fuse_transforms(robot_samples)
        status_img = self._draw_capture_status(
            last_tagged, total_saved=total_saved + 1, current_used=len(camera_samples), current_target=target_samples
        )
        return fused_camera, fused_robot, status_img, len(camera_samples)

    def _init_resume_state(self):
        """Ensure directories exist and preload prior indexed samples."""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.individual_dir, exist_ok=True)
        loaded = self._load_existing_individual_poses()
        self.next_pose_index = self._next_individual_pose_index()
        print(
            f"[INFO] Resume state ready: loaded {loaded} indexed pairs. "
            f"Next index: {self.next_pose_index:06d}"
        )

    def collect_data(self):
        """
        Main keyboard-driven collection loop.

        Controls:
        - Space: capture/fuse/store one pose pair.
        - ESC: stop collection and save a session snapshot.
        """
        i = len(self.camera_poses)
        fusion_target_samples = 3
        fusion_max_extra_frames = 40
        try:
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.0)

                frames_D405 = self.D405_pipeline.wait_for_frames()
                aligned_frames_D405 = self.align_D405.process(frames_D405)
                color_frame_D405 = aligned_frames_D405.get_color_frame()
                depth_frame_D405 = aligned_frames_D405.get_depth_frame()

                if not color_frame_D405 or not depth_frame_D405:
                    continue

                color_image_D405 = np.asanyarray(color_frame_D405.get_data())
                cv2.imshow("Camera Stream", color_image_D405)

                key = cv2.waitKey(1)
                if key == 32:
                    # User requested one capture event; gather a short burst then fuse.
                    fused_cam_pose, fused_robot_pose, tagged_image, used = self._capture_fused_pose_pair(
                        color_image_D405,
                        total_saved=i,
                        target_samples=fusion_target_samples,
                        max_extra_frames=fusion_max_extra_frames,
                    )

                    if fused_cam_pose is not None and fused_robot_pose is not None:
                        idx = self.next_pose_index
                        self.camera_poses[idx] = fused_cam_pose
                        self.robot_poses[idx] = fused_robot_pose
                        self._save_individual_pose_pair(idx, fused_cam_pose, fused_robot_pose)
                        self.next_pose_index += 1
                        i += 1
                        print(
                            f"[INFO] Stored fused pose at index {idx:06d} "
                            f"using {used} detections"
                        )
                    else:
                        print("[WARN] Could not capture a valid fused pose pair, not storing data.")

                    print(f"Number of data points: {i} | Next index: {self.next_pose_index:06d}")
                    cv2.imshow("Detected Tags", tagged_image if tagged_image is not None else color_image_D405)
                    cv2.waitKey(1)

                elif key == 27:
                    print("Exiting out of data collection")
                    break

        finally:
            # Always persist what was collected in this run, even on exceptions.
            cv2.destroyAllWindows()
            os.makedirs(self.data_dir, exist_ok=True)
            session_idx = self._next_pose_session_index(self.data_dir)
            cam_path = os.path.join(self.data_dir, f"tag_T_cam_cameye_{session_idx:03d}.npy")
            rob_path = os.path.join(self.data_dir, f"base_T_hand_cameye_{session_idx:03d}.npy")
            np.save(cam_path, self.camera_poses)
            np.save(rob_path, self.robot_poses)
            print(f"[INFO] Saved camera poses to {cam_path}")
            print(f"[INFO] Saved robot poses to {rob_path}")



def main(args=None):
    """ROS2 entry point."""
    rclpy.init(args=args)
    node = None
    try:
        node = EyeInHandPart1()
        node.collect_data()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
