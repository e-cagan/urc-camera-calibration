#!/usr/bin/env python3
"""
Quick sanity check: undistort a few images and visually confirm straight lines look straighter.
"""

from pathlib import Path
import glob
import cv2
import numpy as np
import yaml

IMAGES_GLOB = "data/images/*"
YAML_PATH = Path("data/output/camera_info.yaml")
OUT_DIR = Path("data/output/undistort_preview")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    with open(YAML_PATH, "r") as f:
        y = yaml.safe_load(f)

    K = np.array(y["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D = np.array(y["distortion_coefficients"]["data"], dtype=np.float64).reshape(1, -1)

    paths = sorted([p for p in glob.glob(IMAGES_GLOB) if p.lower().endswith((".jpg", ".jpeg", ".png"))])
    if not paths:
        raise RuntimeError("No images found.")

    # Just preview first 8 images
    for i, p in enumerate(paths[:8]):
        img = cv2.imread(p)
        if img is None:
            continue

        h, w = img.shape[:2]
        newK, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 1.0, (w, h))
        und = cv2.undistort(img, K, D, None, newK)

        out = OUT_DIR / f"und_{i:02d}.png"
        cv2.imwrite(str(out), und)
        print(f"[OK] {out}")

    print(f"Saved previews to: {OUT_DIR}")

if __name__ == "__main__":
    main()
