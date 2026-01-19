#!/usr/bin/env python3
"""
Offline camera calibration using a chessboard.

Why this script exists:
- We want camera intrinsics (K) and distortion (D) for accurate pose estimation (e.g., ArUco).
- We calibrate once, export a ROS-compatible camera_info.yaml, then reuse it in the robot.

Inputs:
- data/images/*.jpg (or png)
Outputs:
- data/output/camera_info.yaml
- data/output/corners_preview/*.png (debug visualization)
"""

from pathlib import Path
import glob
import cv2
import numpy as np
import yaml

# ----------------------------
# USER CONFIG (edit these)
# ----------------------------
IMAGES_GLOB = "data/images/*"
OUTPUT_DIR = Path("data/output")
CAMERA_NAME = "urc_camera"

# Inner corners (NOT squares). You confirmed 6x9.
PATTERN_SIZE = (9, 6)  # (cols, rows) in OpenCV convention
# Square size in meters (measure your printed board). Example: 0.025 = 25 mm.
SQUARE_SIZE_M = 0.025

# ----------------------------
# Helper: reprojection error
# ----------------------------
def compute_reprojection_error(objpoints, imgpoints, rvecs, tvecs, K, D):
    total_err = 0.0
    total_points = 0

    for objp, imgp, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
        projected = projected.reshape(-1, 2)
        imgp2 = imgp.reshape(-1, 2)

        err = np.linalg.norm(imgp2 - projected, axis=1).sum()
        total_err += err
        total_points += len(objp)

    mean_err = total_err / max(total_points, 1)
    return mean_err


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = OUTPUT_DIR / "corners_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(glob.glob(IMAGES_GLOB))
    image_paths = [p for p in image_paths if p.lower().endswith((".jpg", ".jpeg", ".png"))]

    if len(image_paths) < 10:
        raise RuntimeError(f"Not enough images found. Found={len(image_paths)} at {IMAGES_GLOB}")

    # ----------------------------
    # Build 3D object points
    # Chessboard is planar => Z=0.
    # Each inner corner is spaced by SQUARE_SIZE_M.
    # ----------------------------
    cols, rows = PATTERN_SIZE
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_M

    # We'll collect corresponding 3D-2D points from each image
    objpoints = []
    imgpoints = []

    # Corner refinement criteria (sub-pixel accuracy)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-6)

    # Try robust SB detector if available
    has_sb = hasattr(cv2, "findChessboardCornersSB")

    image_size = None
    used = 0

    for idx, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])  # (width, height)

        # ----------------------------
        # Detect corners
        # Why:
        # - We need precise 2D corner locations.
        # - SB is more robust in low contrast / harder cases.
        # ----------------------------
        found = False
        corners = None

        if has_sb:
            found, corners = cv2.findChessboardCornersSB(gray, PATTERN_SIZE, None)
        else:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, flags)

        if not found or corners is None:
            print(f"[SKIP] No corners: {path}")
            continue

        # If classic detector, refine to sub-pixel
        if not has_sb:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp.copy())
        imgpoints.append(corners)

        # Save a preview image for debugging
        vis = img.copy()
        cv2.drawChessboardCorners(vis, PATTERN_SIZE, corners, found)
        out_path = preview_dir / f"corners_{idx:03d}.png"
        cv2.imwrite(str(out_path), vis)

        used += 1
        print(f"[OK] corners: {path}")

    if used < 10:
        raise RuntimeError(f"Too few usable images with detected corners. Usable={used}")

    print(f"\nUsable images: {used}/{len(image_paths)}")

    # ----------------------------
    # Calibrate camera
    # Why:
    # - Solve for K (intrinsics) and D (distortion).
    # - Also estimates per-image rvec/tvec (camera pose).
    # ----------------------------
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None
    )

    # Reprojection error (pixels)
    mean_err = compute_reprojection_error(objpoints, imgpoints, rvecs, tvecs, K, D)

    print("\n===== Calibration Results =====")
    print(f"RMS (cv2.calibrateCamera): {ret}")
    print("K (camera matrix):\n", K)
    print("D (dist coeffs):\n", D.ravel())
    print(f"Mean reprojection error (px): {mean_err:.4f}")
    print(f"Image size (w,h): {image_size}")

    # ----------------------------
    # Export ROS camera_info.yaml
    # Why:
    # - ROS camera drivers can publish CameraInfo from this YAML.
    # - Your perception node uses CameraInfo to set self.K and self.D.
    # ----------------------------
    K_list = K.reshape(-1).tolist()
    # OpenCV returns D as (k1,k2,p1,p2,k3) in many cases; could be longer depending on model.
    D_list = D.reshape(-1).tolist()

    P = np.array([
        [K[0, 0], 0.0,     K[0, 2], 0.0],
        [0.0,     K[1, 1], K[1, 2], 0.0],
        [0.0,     0.0,     1.0,     0.0],
    ], dtype=np.float64)

    yaml_data = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "camera_name": CAMERA_NAME,
        "camera_matrix": {
            "rows": 3,
            "cols": 3,
            "data": K_list,
        },
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {
            "rows": 1,
            "cols": len(D_list),
            "data": D_list,
        },
        "rectification_matrix": {
            "rows": 3,
            "cols": 3,
            "data": np.eye(3, dtype=np.float64).reshape(-1).tolist(),
        },
        # P is usually K extended to 3x4 for monocular
        "projection_matrix": {
            "rows": 3,
            "cols": 4,
            "data": P.reshape(-1).astype(float).tolist(),  # <-- kritik
        },
    }

    out_yaml = OUTPUT_DIR / "camera_info.yaml"
    with open(out_yaml, "w") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False)

    print(f"\nSaved: {out_yaml}")
    print(f"Corner previews: {preview_dir}")


if __name__ == "__main__":
    main()
