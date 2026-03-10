#!/usr/bin/env python3

"""
Eye-in-hand calibration pipeline - Part 2 (AX=XB solving).

What this script does:
- Loads synchronized camera/robot poses saved by Part 1.
- Tries multiple frame-direction conventions and OpenCV hand-eye methods.
- Also solves AX=XB with robust nonlinear least squares.
- Scores every candidate by AX=XB residuals and saves the best `hand_T_cam`.

Key output:
- `calibration_outputs/hand_T_cam_cameye_opencv.npy`
  Estimated transform from hand/control-frame to camera frame.

This file is intentionally explicit and verbose so collaborators can modify:
- frame-direction assumptions
- plausibility thresholds
- scoring logic
for their own robot/camera stack.
"""

import argparse
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


class EyeInHandPart2:
    """Part 2: standalone brute-force AX=XB solve for hand_T_cam."""

    def __init__(self, data_dir="./new_calib_data"):
        self.data_dir = data_dir
        self.individual_dir = os.path.join(self.data_dir, "individual_cameye")
        self.output_transform_path = "calibration_outputs/hand_T_cam_cameye_opencv.npy"
        self.output_trials_path = "calibration_outputs/axxb_all_trials_cameye.json"
        # Physical sanity gate for hand_T_cam translation magnitude.
        # Tune this if your camera is mounted farther from control_frame.
        self.max_hand_to_cam_translation_m = 0.40

    def _invert_se3(self, T):
        """Fast inverse for rigid transform [R t; 0 1]."""
        Rm = T[:3, :3]
        t = T[:3, 3]
        Ti = np.eye(4, dtype=np.float64)
        Ti[:3, :3] = Rm.T
        Ti[:3, 3] = -Rm.T @ t
        return Ti

    def _rot_err_deg(self, Rm):
        """Convert a rotation matrix delta into single angle error (degrees)."""
        tr = float(np.clip((np.trace(Rm) - 1.0) / 2.0, -1.0, 1.0))
        return float(np.degrees(np.arccos(tr)))

    def _T_to_Rt(self, T):
        """Split homogeneous transform into OpenCV-style R and 3x1 t."""
        Rm = T[:3, :3].astype(np.float64)
        t = T[:3, 3].astype(np.float64).reshape(3, 1)
        return Rm, t

    def _Rt_to_T(self, Rm, t):
        """Pack R and t back into a 4x4 homogeneous transform."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(Rm, dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
        return T

    def _is_proper_rotation(self, Rm, det_tol=1e-3, ortho_tol=1e-3):
        """
        Validate SO(3): det(R) ~= +1 and R^T R ~= I.

        This filters numeric/pathological outputs before downstream scoring.
        """
        det = float(np.linalg.det(Rm))
        if abs(det - 1.0) > det_tol:
            return False
        should_be_I = Rm.T @ Rm
        return float(np.linalg.norm(should_be_I - np.eye(3), ord="fro")) <= ortho_tol

    def _is_plausible_transform(self, X):
        """
        Lightweight physics sanity check.

        Reject transforms that imply impossible camera-to-hand distance.
        """
        if not self._is_proper_rotation(X[:3, :3]):
            return False
        t_norm = float(np.linalg.norm(X[:3, 3]))
        return t_norm <= float(self.max_hand_to_cam_translation_m)

    def _T_to_params(self, T):
        """Map SE(3) to 6D optimization params [rotvec(3), t(3)]."""
        rotvec = R.from_matrix(T[:3, :3]).as_rotvec()
        t = T[:3, 3]
        return np.concatenate([rotvec, t]).astype(np.float64)

    def _params_to_T(self, params):
        """Map 6D optimization params back to 4x4 SE(3)."""
        params = np.asarray(params, dtype=np.float64).reshape(6)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R.from_rotvec(params[:3]).as_matrix()
        T[:3, 3] = params[3:]
        return T

    def _axxb_residuals(self, A_list, B_list, X):
        """
        Compute interpretable AX=XB residual summary for one candidate X.

        We report both rotation and translation residual statistics to compare
        conventions/methods in a way that is easy to inspect in logs.
        """
        rot_res = []
        trans_res = []
        for A, B in zip(A_list, B_list):
            left = A @ X
            right = X @ B
            d = self._invert_se3(left) @ right
            rot_res.append(self._rot_err_deg(d[:3, :3]))
            trans_res.append(float(np.linalg.norm(d[:3, 3])))

        rot_res = np.asarray(rot_res, dtype=np.float64)
        trans_res = np.asarray(trans_res, dtype=np.float64)
        return {
            "rot_mean_deg": float(rot_res.mean()),
            "rot_std_deg": float(rot_res.std()),
            "rot_median_deg": float(np.median(rot_res)),
            "trans_mean_m": float(trans_res.mean()),
            "trans_std_m": float(trans_res.std()),
            "trans_median_m": float(np.median(trans_res)),
            "n_pairs": int(len(A_list)),
        }

    def _axxb_residual_vector(self, A_list, B_list, params, trans_weight=1.0):
        """
        Residual vector for least-squares optimization.

        Each pair contributes 6 residuals:
        - 3 from rotational delta (as rotvec)
        - 3 from translational delta (optionally weighted)
        """
        X = self._params_to_T(params)
        vec = []
        for A, B in zip(A_list, B_list):
            left = A @ X
            right = X @ B
            d = self._invert_se3(left) @ right
            rvec = R.from_matrix(d[:3, :3]).as_rotvec()
            tvec = d[:3, 3] * trans_weight
            vec.extend(rvec.tolist())
            vec.extend(tvec.tolist())
        return np.asarray(vec, dtype=np.float64)

    def _solve_axxb_least_squares(self, A_list, B_list, num_starts=8, trans_weight=1.0):
        """
        Solve AX=XB by robust nonlinear least squares with multi-start.

        Multi-start helps avoid poor local minima for challenging datasets.
        """
        starts = [np.zeros(6, dtype=np.float64)]
        rng = np.random.default_rng(42)
        for _ in range(max(0, num_starts - 1)):
            # Randomized initializations around reasonable scale.
            rot_seed = rng.normal(0.0, 0.8, size=3)
            trans_seed = rng.normal(0.0, 0.15, size=3)
            starts.append(np.concatenate([rot_seed, trans_seed]).astype(np.float64))

        best_cost = np.inf
        best_result = None
        for p0 in starts:
            result = least_squares(
                fun=lambda p: self._axxb_residual_vector(A_list, B_list, p, trans_weight=trans_weight),
                x0=p0,
                method="trf",
                loss="soft_l1",
                # `soft_l1` reduces outlier influence from occasional bad samples.
                f_scale=0.02,
                max_nfev=3000,
            )
            if result.cost < best_cost:
                best_cost = float(result.cost)
                best_result = result

        if best_result is None:
            raise RuntimeError("Least-squares solver failed to produce a result.")
        return self._params_to_T(best_result.x)

    def _build_pose_lists(self, T_BE, T_CM, robot_dir, cam_dir):
        """
        Materialize pose lists for a specific frame-direction hypothesis.

        Why this exists:
        Different labs/data sources may save transforms in opposite directions.
        This helper centralizes all "invert or not" logic before solving.
        """
        T_g2b_list, T_t2c_list = [], []
        R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
        for Tbe, Tcm in zip(T_BE, T_CM):
            if robot_dir == "B_T_E":
                Tg2b = Tbe
            elif robot_dir == "E_T_B":
                Tg2b = self._invert_se3(Tbe)
            else:
                raise ValueError(robot_dir)

            if cam_dir == "C_T_M":
                Tt2c = Tcm
            elif cam_dir == "M_T_C":
                Tt2c = self._invert_se3(Tcm)
            else:
                raise ValueError(cam_dir)

            T_g2b_list.append(Tg2b)
            T_t2c_list.append(Tt2c)

            R1, t1 = self._T_to_Rt(Tg2b)
            R2, t2 = self._T_to_Rt(Tt2c)
            R_g2b.append(R1)
            t_g2b.append(t1)
            R_t2c.append(R2)
            t_t2c.append(t2)

        return R_g2b, t_g2b, R_t2c, t_t2c, T_g2b_list, T_t2c_list

    def _solve_handeye_axxb_bruteforce(self, robot_poses_dict, cam_poses_dict):
        """
        Try all OpenCV hand-eye methods across direction conventions.

        For each trial:
        1) Build motion pairs A and B.
        2) Solve via OpenCV.
        3) Test both output interpretations for X.
        4) Filter implausible/improper outputs.
        5) Score by AX=XB residual quality.
        """
        common_keys = sorted(set(robot_poses_dict.keys()) & set(cam_poses_dict.keys()))
        if len(common_keys) < 4:
            raise ValueError("Need at least 4 common poses for AX=XB calibration.")

        T_BE = [np.asarray(robot_poses_dict[k], dtype=np.float64) for k in common_keys]
        T_CM = [np.asarray(cam_poses_dict[k], dtype=np.float64) for k in common_keys]

        method_map = {
            "TSAI": cv2.CALIB_HAND_EYE_TSAI,
            "PARK": cv2.CALIB_HAND_EYE_PARK,
            "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
            "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
            "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
        }

        robot_dirs = ["B_T_E", "E_T_B"]
        cam_dirs = ["C_T_M", "M_T_C"]
        out_interps = ["X = inv(cam2gripper)", "X = cam2gripper"]

        scored = []
        skipped_improper = 0
        skipped_implausible = 0
        for method_name, method_const in method_map.items():
            for robot_dir in robot_dirs:
                for cam_dir in cam_dirs:
                    R_g2b, t_g2b, R_t2c, t_t2c, T_g2b, T_t2c = self._build_pose_lists(
                        T_BE, T_CM, robot_dir=robot_dir, cam_dir=cam_dir
                    )

                    A = [self._invert_se3(T_g2b[i]) @ T_g2b[i + 1] for i in range(len(T_g2b) - 1)]
                    B = [self._invert_se3(T_t2c[i]) @ T_t2c[i + 1] for i in range(len(T_t2c) - 1)]

                    try:
                        R_cam2grip, t_cam2grip = cv2.calibrateHandEye(
                            R_g2b, t_g2b, R_t2c, t_t2c, method=method_const
                        )
                    except Exception:
                        continue

                    T_cam2grip = self._Rt_to_T(R_cam2grip, t_cam2grip)
                    for interp in out_interps:
                        # OpenCV output interpretation can vary by convention docs.
                        # Keep both and let residuals decide.
                        X = self._invert_se3(T_cam2grip) if interp == "X = inv(cam2gripper)" else T_cam2grip
                        if not self._is_proper_rotation(X[:3, :3]):
                            skipped_improper += 1
                            continue
                        if not self._is_plausible_transform(X):
                            skipped_implausible += 1
                            continue
                        residuals = self._axxb_residuals(A, B, X)
                        key = (residuals["rot_mean_deg"], residuals["trans_mean_m"])
                        scored.append(
                            (
                                key,
                                {
                                    "method": method_name,
                                    "robot_dir": robot_dir,
                                    "cam_dir": cam_dir,
                                    "output_interp": interp,
                                    "X": X,
                                    "residuals": residuals,
                                },
                            )
                        )

        if not scored:
            raise RuntimeError(
                "No valid OpenCV AX=XB trials with proper rotations (det(R)=+1). "
                "Check pose diversity / data quality."
            )

        if skipped_improper > 0:
            print(f"[INFO] Skipped {skipped_improper} improper solutions with det(R)!=+1.")
        if skipped_implausible > 0:
            print(
                f"[INFO] Skipped {skipped_implausible} implausible solutions with "
                f"||t_hand_to_cam|| > {self.max_hand_to_cam_translation_m:.3f} m."
            )

        scored.sort(key=lambda x: x[0])
        _, best = scored[0]

        return best["X"], best, scored

    def _solve_handeye_axxb_lsq_bruteforce(self, robot_poses_dict, cam_poses_dict):
        """
        Solve AX=XB with custom least-squares across direction conventions.

        This acts as an independent check against OpenCV-only solutions.
        """
        common_keys = sorted(set(robot_poses_dict.keys()) & set(cam_poses_dict.keys()))
        if len(common_keys) < 4:
            raise ValueError("Need at least 4 common poses for AX=XB calibration.")

        T_BE = [np.asarray(robot_poses_dict[k], dtype=np.float64) for k in common_keys]
        T_CM = [np.asarray(cam_poses_dict[k], dtype=np.float64) for k in common_keys]

        robot_dirs = ["B_T_E", "E_T_B"]
        cam_dirs = ["C_T_M", "M_T_C"]

        scored = []
        skipped_implausible = 0
        for robot_dir in robot_dirs:
            for cam_dir in cam_dirs:
                _, _, _, _, T_g2b, T_t2c = self._build_pose_lists(
                    T_BE, T_CM, robot_dir=robot_dir, cam_dir=cam_dir
                )

                A = [self._invert_se3(T_g2b[i]) @ T_g2b[i + 1] for i in range(len(T_g2b) - 1)]
                B = [self._invert_se3(T_t2c[i]) @ T_t2c[i + 1] for i in range(len(T_t2c) - 1)]
                if len(A) < 3:
                    # Too few relative motions for stable optimization.
                    continue

                try:
                    X = self._solve_axxb_least_squares(A, B, num_starts=8, trans_weight=1.0)
                except Exception:
                    continue

                if not self._is_proper_rotation(X[:3, :3]):
                    continue
                if not self._is_plausible_transform(X):
                    skipped_implausible += 1
                    continue

                residuals = self._axxb_residuals(A, B, X)
                key = (residuals["rot_mean_deg"], residuals["trans_mean_m"])
                scored.append(
                    (
                        key,
                        {
                            "method": "LEAST_SQUARES",
                            "robot_dir": robot_dir,
                            "cam_dir": cam_dir,
                            "output_interp": "X = optimized",
                            "X": X,
                            "residuals": residuals,
                        },
                    )
                )

        if not scored:
            raise RuntimeError(
                "No valid least-squares AX=XB trials found. "
                "Check pose diversity / data quality."
            )
        if skipped_implausible > 0:
            print(
                f"[INFO] Skipped {skipped_implausible} implausible LSQ solutions with "
                f"||t_hand_to_cam|| > {self.max_hand_to_cam_translation_m:.3f} m."
            )

        scored.sort(key=lambda x: x[0])
        _, best = scored[0]

        return best["X"], best, scored

    def _print_scored_table(self, scored, title="\nAll AX=XB candidates (sorted):"):
        """Pretty-print ranked candidate table for quick human inspection."""
        print(title)
        for idx, (_, entry) in enumerate(scored):
            res = entry["residuals"]
            print(
                f"{idx:2d} | {entry['method']:13s} | robot={entry['robot_dir']:5s} "
                f"cam={entry['cam_dir']:5s} out={entry['output_interp']:18s} | "
                f"rot_mean={res['rot_mean_deg']:.6f} deg, rot_std={res['rot_std_deg']:.6f} deg | "
                f"trans_mean={res['trans_mean_m'] * 1000.0:.3f} mm, trans_std={res['trans_std_m'] * 1000.0:.3f} mm"
            )

    def _parse_indexed_filename(self, name, prefix, suffix):
        """Parse integer index from known filename pattern, else return None."""
        if not (name.startswith(prefix) and name.endswith(suffix)):
            return None
        idx_str = name[len(prefix):-len(suffix)]
        if idx_str.isdigit():
            return int(idx_str)
        return None

    def _load_indexed_pose_pairs(self):
        """
        Load one-file-per-pose data (preferred format from Part 1 resume flow).

        Accepts both "new" and "legacy" filename prefixes for compatibility.
        """
        cam_prefix_new = "tag_T_cam_cameye_"
        rob_prefix_new = "base_T_hand_cameye_"
        cam_prefix_old = "camera_pose_cameye_"
        rob_prefix_old = "robot_pose_cameye_"
        suffix = ".npy"

        all_camera = {}
        all_robot = {}
        used_indices = []

        if not os.path.isdir(self.individual_dir):
            return all_camera, all_robot, used_indices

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
                cam_pose = np.asarray(np.load(cam_path), dtype=np.float64)
                rob_pose = np.asarray(np.load(rob_path), dtype=np.float64)
                if cam_pose.shape != (4, 4) or rob_pose.shape != (4, 4):
                    # Hard guard: AX=XB expects one rigid transform per sample.
                    print(f"[WARN] Skipping indexed pose {idx:06d}: expected 4x4 matrices")
                    continue
                all_camera[idx] = cam_pose
                all_robot[idx] = rob_pose
                used_indices.append(idx)
            except Exception as e:
                print(f"[WARN] Failed loading indexed pose {idx:06d}: {e}")

        return all_camera, all_robot, used_indices

    def _load_all_pose_sessions(self):
        """
        Load per-session dictionary snapshots as fallback.

        Session dictionaries can have overlapping keys; this routine remaps keys
        to globally unique IDs so all sessions can be merged safely.
        """
        cam_prefix_new = "tag_T_cam_cameye_"
        rob_prefix_new = "base_T_hand_cameye_"
        cam_prefix_old = "camera_poses_cameye_"
        rob_prefix_old = "robot_poses_cameye_"
        suffix = ".npy"

        all_camera = {}
        all_robot = {}
        used_sessions = []

        if os.path.isdir(self.data_dir):
            cam_indices = set()
            rob_indices = set()
            for name in os.listdir(self.data_dir):
                if name.endswith(suffix):
                    if name.startswith(cam_prefix_new):
                        idx_str = name[len(cam_prefix_new):-len(suffix)]
                        if idx_str.isdigit():
                            cam_indices.add(int(idx_str))
                    elif name.startswith(cam_prefix_old):
                        idx_str = name[len(cam_prefix_old):-len(suffix)]
                        if idx_str.isdigit():
                            cam_indices.add(int(idx_str))
                    elif name.startswith(rob_prefix_new):
                        idx_str = name[len(rob_prefix_new):-len(suffix)]
                        if idx_str.isdigit():
                            rob_indices.add(int(idx_str))
                    elif name.startswith(rob_prefix_old):
                        idx_str = name[len(rob_prefix_old):-len(suffix)]
                        if idx_str.isdigit():
                            rob_indices.add(int(idx_str))

            for idx in sorted(cam_indices & rob_indices):
                cam_path_new = os.path.join(self.data_dir, f"{cam_prefix_new}{idx:03d}{suffix}")
                rob_path_new = os.path.join(self.data_dir, f"{rob_prefix_new}{idx:03d}{suffix}")
                cam_path_old = os.path.join(self.data_dir, f"{cam_prefix_old}{idx:03d}{suffix}")
                rob_path_old = os.path.join(self.data_dir, f"{rob_prefix_old}{idx:03d}{suffix}")
                cam_path = cam_path_new if os.path.exists(cam_path_new) else cam_path_old
                rob_path = rob_path_new if os.path.exists(rob_path_new) else rob_path_old
                try:
                    cam = np.load(cam_path, allow_pickle=True).item()
                    rob = np.load(rob_path, allow_pickle=True).item()
                except Exception as e:
                    print(f"[WARN] Failed loading session {idx:03d}: {e}")
                    continue

                common = sorted(set(cam.keys()) & set(rob.keys()))
                if len(common) == 0:
                    print(f"[WARN] Session {idx:03d} has no common keys; skipping.")
                    continue

                for k in common:
                    try:
                        k_int = int(k)
                    except Exception:
                        continue
                    # Namespace by session index to avoid key collisions.
                    new_key = idx * 10_000_000_000 + k_int
                    while new_key in all_camera or new_key in all_robot:
                        new_key += 1
                    all_camera[new_key] = cam[k]
                    all_robot[new_key] = rob[k]
                used_sessions.append(idx)

        if len(all_camera) == 0:
            # Legacy fallback: single aggregate files with dict payload.
            fallback_pairs = [
                (
                    os.path.join(self.data_dir, "tag_T_cam_cameye.npy"),
                    os.path.join(self.data_dir, "base_T_hand_cameye.npy"),
                ),
                (
                    os.path.join(self.data_dir, "camera_poses_cameye.npy"),
                    os.path.join(self.data_dir, "robot_poses_cameye.npy"),
                ),
            ]
            chosen = next(((c, r) for c, r in fallback_pairs if os.path.exists(c) and os.path.exists(r)), None)
            if chosen is not None:
                legacy_cam, legacy_rob = chosen
                cam = np.load(legacy_cam, allow_pickle=True).item()
                rob = np.load(legacy_rob, allow_pickle=True).item()
                common = sorted(set(cam.keys()) & set(rob.keys()))
                for k in common:
                    try:
                        k_int = int(k)
                    except Exception:
                        continue
                    all_camera[k_int] = cam[k]
                    all_robot[k_int] = rob[k]
                used_sessions.append(0)

        return all_camera, all_robot, used_sessions

    def run(self):
        """
        Main entry:
        - Load data.
        - Build/score OpenCV and LSQ candidates.
        - Save best transform + ranked trial table.
        """
        camera_poses, robot_poses, used_indices = self._load_indexed_pose_pairs()
        source_label = "indexed files"

        if len(camera_poses) == 0 or len(robot_poses) == 0:
            camera_poses, robot_poses, used_sessions = self._load_all_pose_sessions()
            source_label = "session files"
        else:
            used_sessions = []

        if len(camera_poses) == 0 or len(robot_poses) == 0:
            print(f"[ERROR] No pose data found in {self.data_dir}")
            return

        common_keys = sorted(set(camera_poses.keys()) & set(robot_poses.keys()))
        if len(common_keys) < 4:
            print("[ERROR] Not enough common poses for AX=XB calibration (need at least 4).")
            return

        if source_label == "indexed files":
            print("Loaded camera pose indices:", list(camera_poses.keys()))
            print("Loaded robot pose indices:", list(robot_poses.keys()))
            print(
                f"Loaded source: {source_label} | indexed pairs: {len(used_indices)} | "
                f"merged common samples: {len(common_keys)}"
            )
        else:
            print("Loaded camera pose indices:", list(camera_poses.keys()))
            print("Loaded robot pose indices:", list(robot_poses.keys()))
            print(
                f"Loaded source: {source_label} | sessions: {used_sessions} | "
                f"merged common samples: {len(common_keys)}"
            )

        _, _, scored_cv = self._solve_handeye_axxb_bruteforce(
            robot_poses_dict=robot_poses,
            cam_poses_dict=camera_poses,
        )
        _, _, scored_lsq = self._solve_handeye_axxb_lsq_bruteforce(
            robot_poses_dict=robot_poses,
            cam_poses_dict=camera_poses,
        )
        all_scored = scored_cv + scored_lsq
        if not all_scored:
            raise RuntimeError("No valid AX=XB candidates found from OpenCV or least-squares.")
        all_scored.sort(key=lambda x: x[0])
        self._print_scored_table(all_scored)
        # "Best" is defined by lexicographic sort of (rot_mean_deg, trans_mean_m).
        hand_T_cam = all_scored[0][1]["X"]
        best_meta = all_scored[0][1]

        print("\nBest convention:")
        print(
            f"method={best_meta['method']}, robot_dir={best_meta['robot_dir']}, "
            f"cam_dir={best_meta['cam_dir']}, output={best_meta['output_interp']}"
        )
        best_res = best_meta["residuals"]
        print(
            "Best residuals: "
            f"rot_mean={best_res['rot_mean_deg']:.6f} deg, "
            f"rot_std={best_res['rot_std_deg']:.6f} deg, "
            f"rot_median={best_res['rot_median_deg']:.6f} deg | "
            f"trans_mean={best_res['trans_mean_m'] * 1000.0:.3f} mm, "
            f"trans_std={best_res['trans_std_m'] * 1000.0:.3f} mm, "
            f"trans_median={best_res['trans_median_m'] * 1000.0:.3f} mm | "
            f"pairs={best_res['n_pairs']}"
        )
        print("\nEstimated Camera-to-Hand Transform (hand_T_cam):")
        print(hand_T_cam)
        print("\nDet(R):", np.linalg.det(hand_T_cam[:3, :3]))

        os.makedirs("calibration_outputs", exist_ok=True)
        np.save(self.output_transform_path, hand_T_cam)

        all_trials_payload = []
        for rank, (_, entry) in enumerate(all_scored):
            # Save compact metrics for offline comparison/version tracking.
            res = entry["residuals"]
            all_trials_payload.append(
                {
                    "rank": rank,
                    "method": entry["method"],
                    "robot_dir": entry["robot_dir"],
                    "cam_dir": entry["cam_dir"],
                    "output_interp": entry["output_interp"],
                    "rot_mean_deg": res["rot_mean_deg"],
                    "rot_std_deg": res["rot_std_deg"],
                    "rot_median_deg": res["rot_median_deg"],
                    "trans_mean_mm": res["trans_mean_m"] * 1000.0,
                    "trans_std_mm": res["trans_std_m"] * 1000.0,
                    "trans_median_mm": res["trans_median_m"] * 1000.0,
                    "n_pairs": res["n_pairs"],
                }
            )

        with open(self.output_trials_path, "w", encoding="utf-8") as f:
            json.dump(all_trials_payload, f, indent=2)

        print(f"Saved calibration to {self.output_transform_path}")
        print(f"Saved brute-force trial table to {self.output_trials_path}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Eye-in-hand AX=XB calibration")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./new_calib_data",
        help="Directory containing calibration pose data",
    )
    args = parser.parse_args()
    EyeInHandPart2(data_dir=args.data_dir).run()


if __name__ == "__main__":
    main()
