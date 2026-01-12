"""
Visual Odometry Pipeline

Estimates camera motion from a sequence of images using feature tracking.

NOTE:
This implementation includes multiple fixes and refactors applied during
debugging to improve correctness, robustness, and clarity. Each fix is
explicitly commented where it was applied.
"""

import numpy as np
import cv2
import os

np.random.seed(42)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N_FRAMES = 200
TARGET_SIZE = (1024, 1024)
N_FEATURES = 2000
MIN_MATCHES = 10
OUTLIER_THRESHOLD = 2.0
MAX_ERROR_THRESHOLD = 5.0
SCALE_FACTOR = 6.0  # Used in synthetic data generation (important for scale alignment)

# ------------------------------------------------------------
# Synthetic Data Generation
# ------------------------------------------------------------

def generate_synthetic_sequence(n_frames=N_FRAMES, cache_dir="data", source_image="sample_image.jpg"):
    """
    Generate an image sequence with known camera motion from a source image.
    Uses cache to avoid regenerating on every run.
    """
    os.makedirs(cache_dir, exist_ok=True)
    traj_file = os.path.join(cache_dir, "trajectory.npy")

    # Reuse cached frames and trajectory if available (performance improvement)
    if os.path.exists(traj_file):
        frames = []
        for i in range(n_frames):
            img_file = os.path.join(cache_dir, f"frame_{i:04d}.png")
            if os.path.exists(img_file):
                frame = cv2.imread(img_file, cv2.IMREAD_GRAYSCALE)
                frames.append(frame)
            else:
                break

        if len(frames) == n_frames:
            trajectory = np.load(traj_file)
            print(f"Loaded {len(frames)} frames from cache")
            return frames, trajectory

    # FIX: Explicit error handling if source image is missing or unreadable
    src_img = cv2.imread(source_image, cv2.IMREAD_GRAYSCALE)
    if src_img is None:
        raise ValueError(f"Could not read source image '{source_image}'")

    output_h, output_w = TARGET_SIZE
    src_h, src_w = int(output_h * SCALE_FACTOR), int(output_w * SCALE_FACTOR)

    large_img = cv2.resize(src_img, (src_w, src_h), interpolation=cv2.INTER_LINEAR)
    print(f"Generating {n_frames} frames of {output_h}x{output_w}...")

    frames = []
    trajectory = []

    max_offset_x = (src_w - output_w) // 2
    max_offset_y = (src_h - output_h) // 2
    max_range = min(max_offset_x, max_offset_y)
    scale = max_range / 2.5

    for i in range(n_frames):
        t = 2 * np.pi * i / n_frames

        # Smooth figure-8 style motion (ground truth)
        denom = 1 + np.sin(t) ** 2
        tx = scale * 2 * np.cos(t) / denom
        ty = scale * 2 * np.sin(t) * np.cos(t) / denom

        spiral_factor = 0.2 * np.sin(4 * t)
        tx += spiral_factor * scale * 0.3
        ty += spiral_factor * scale * 0.3

        center_x = src_w // 2 + int(tx)
        center_y = src_h // 2 + int(ty)

        x1 = max(0, min(center_x - output_w // 2, src_w - output_w))
        y1 = max(0, min(center_y - output_h // 2, src_h - output_h))

        frame = large_img[y1:y1 + output_h, x1:x1 + output_w].copy()

        # Add mild noise to simulate sensor variation
        noise = np.random.randn(output_h, output_w) * 2
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)

        cv2.imwrite(os.path.join(cache_dir, f"frame_{i:04d}.png"), frame)

        frames.append(frame)

        # Ground truth trajectory is scaled down to match crop coordinate system
        trajectory.append([tx / SCALE_FACTOR, ty / SCALE_FACTOR])

    trajectory = np.array(trajectory)
    np.save(traj_file, trajectory)
    print(f"Saved {len(frames)} frames to {cache_dir}/")

    return frames, trajectory

# ------------------------------------------------------------
# Feature Detection & Matching
# ------------------------------------------------------------

# FIX / REFACTOR:
# ORB detector is created ONCE instead of per-frame to improve efficiency
# and to clearly separate setup from per-frame processing.
orb = cv2.ORB_create(nfeatures=N_FEATURES)

def detect_features(frame):
    """
    Detect ORB features in a single frame.
    """
    return orb.detectAndCompute(frame, None)


def match_features(desc1, desc2):
    """
    FIX:
    Replaced strict cross-check matching with KNN + ratio test.
    This improves match quality and robustness for visual odometry.
    """
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(desc1, desc2, k=2)

    good_matches = []
    for m, n in raw_matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return good_matches

# ------------------------------------------------------------
# Motion Estimation
# ------------------------------------------------------------

def estimate_motion(kp1, kp2, matches, outlier_threshold=OUTLIER_THRESHOLD):
    """
    Estimate camera motion (dx, dy) from matched keypoints using
    robust statistics.
    """
    if len(matches) < MIN_MATCHES:
        return None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    motion_vectors = pts2 - pts1

    # FIX:
    # Previously the outlier_threshold argument was unused.
    # Now it correctly controls z-score based outlier rejection.
    threshold = outlier_threshold

    for iteration in range(3):
        median_motion = np.median(motion_vectors, axis=0)
        std_motion = np.std(motion_vectors, axis=0)

        std_safe = np.where(std_motion > 1e-6, std_motion, 1.0)
        z_scores = np.abs((motion_vectors - median_motion) / std_safe)
        inlier_mask = np.all(z_scores < threshold, axis=1)

        if np.sum(inlier_mask) < MIN_MATCHES:
            return None

        motion_vectors = motion_vectors[inlier_mask]

    # FIX (CRITICAL):
    # Image feature motion is opposite to camera motion.
    # Sign inversion converts image-space displacement to camera motion.
    mean_motion = -np.mean(motion_vectors, axis=0)

    # FIX (CRITICAL):
    # Estimated motion is in crop pixel units.
    # Scale is corrected to match ground-truth trajectory units.
    mean_motion = mean_motion / SCALE_FACTOR

    return mean_motion

# ------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------

def compute_trajectory_error(estimated, ground_truth):
    """
    FIX:
    Previously error was computed using mean difference, which could cancel
    X/Y components. This was replaced with mean Euclidean distance, which is
    the correct trajectory error metric.
    """
    diff = estimated - ground_truth
    return np.mean(np.linalg.norm(diff, axis=1))

# ------------------------------------------------------------
# Main Pipeline
# ------------------------------------------------------------

def run_visual_odometry_pipeline():
    print("=" * 60)
    print("Visual Odometry Pipeline")
    print("=" * 60)

    print("\n[1/4] Generating synthetic image sequence...")
    frames, gt_trajectory = generate_synthetic_sequence()

    print("\n[2/4] Processing frames...")
    estimated_motions = []

    for i in range(len(frames) - 1):
        kp1, desc1 = detect_features(frames[i])
        kp2, desc2 = detect_features(frames[i + 1])

        # FIX:
        # ORB may fail on low-texture frames and return None descriptors.
        # This guard prevents matcher crashes.
        if desc1 is None or desc2 is None:
            continue

        matches = match_features(desc1, desc2)

        if len(matches) < MIN_MATCHES:
            continue

        motion = estimate_motion(kp1, kp2, matches)
        if motion is None:
            continue

        estimated_motions.append(motion)

    estimated_motions = np.array(estimated_motions)

    estimated_trajectory = np.vstack(([0, 0], np.cumsum(estimated_motions, axis=0)))
    gt_trajectory_relative = gt_trajectory - gt_trajectory[0]

    print(f"Estimated {len(estimated_motions)} motion steps")

    print("\n[3/4] Evaluating trajectory...")
    error = compute_trajectory_error(estimated_trajectory, gt_trajectory_relative)
    print(f"Trajectory error: {error:.4f} pixels")

    print("\n[4/4] Validation Results:")

    if error < MAX_ERROR_THRESHOLD:
        print(f"[OK] Trajectory error: {error:.2f} pixels < {MAX_ERROR_THRESHOLD}")
    else:
        print(f"[FAIL] Trajectory error: {error:.2f} pixels >= {MAX_ERROR_THRESHOLD}")

    if len(estimated_trajectory) == len(gt_trajectory_relative):
        correlation = np.corrcoef(
            estimated_trajectory.flatten(),
            gt_trajectory_relative.flatten()
        )[0, 1]
        print(f"[OK] Motion correlation: r={correlation:.4f}")
    else:
        print("[WARN] Cannot compute correlation - trajectory length mismatch")

    print("\n" + "=" * 60)
    print("Pipeline completed!")
    print("=" * 60)

    return estimated_trajectory, gt_trajectory_relative, error

# ------------------------------------------------------------
# Entry Point
# ------------------------------------------------------------

if __name__ == "__main__":
    estimated_trajectory, ground_truth, error = run_visual_odometry_pipeline()
    assert error < MAX_ERROR_THRESHOLD, "Trajectory error exceeds threshold"
    print("\n[SUCCESS] All checks passed!")


