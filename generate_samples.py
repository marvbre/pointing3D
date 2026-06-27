"""
Generate pointing samples using rigid-body IK.

For each sample:
  1. Sample a yaw / pitch angle within the configured constraints.
  2. Compute the target 3-D point in body frame.
  3. Rotate ALL arm joints as a rigid body around the shoulder pivot so that
     the rest pointing direction aligns with the direction to the target.
     The hand/finger shape is preserved exactly — only orientation changes.

Usage:
    python generate_samples.py [--config config.yaml] [--dataset dataset_poses.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


# ── IK helpers ────────────────────────────────────────────────────────────────

def rotation_from_to(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """
    3×3 rotation matrix that rotates unit vector v_from onto unit vector v_to
    using Rodrigues' formula. Handles the anti-parallel edge case.
    """
    v_from = v_from / np.linalg.norm(v_from)
    v_to = v_to / np.linalg.norm(v_to)

    dot = float(np.clip(np.dot(v_from, v_to), -1.0, 1.0))

    if dot > 1.0 - 1e-9:
        return np.eye(3)

    if dot < -1.0 + 1e-9:
        # Anti-parallel: choose an arbitrary perpendicular axis
        perp = np.array([1.0, 0.0, 0.0])
        if abs(v_from[0]) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        axis = np.cross(v_from, perp)
        axis /= np.linalg.norm(axis)
        return _rodrigues(axis, np.pi)

    axis = np.cross(v_from, v_to)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(dot)
    return _rodrigues(axis, angle)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([
        [0,        -axis[2],  axis[1]],
        [axis[2],   0,       -axis[0]],
        [-axis[1],  axis[0],  0      ],
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def yaw_pitch_to_direction(yaw_deg: float, pitch_deg: float, pointing_arm: str) -> np.ndarray:
    """
    Convert (yaw, pitch) to a unit direction vector in body frame.

    yaw=0°   → straight forward (+Z)
    yaw=90°  → directly to the pointing-arm side
    yaw=180° → straight backward (-Z)
    pitch=0° → horizontal; positive=up, negative=down
    """
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)

    side = 1.0 if pointing_arm == "left" else -1.0

    dx = side * np.sin(yaw) * np.cos(pitch)
    dy = np.sin(pitch)
    dz = np.cos(yaw) * np.cos(pitch)
    return np.array([dx, dy, dz])


def apply_rigid_ik(
    joints_body: np.ndarray,
    arm_indices: list,
    shoulder_idx: int,
    rest_dir: np.ndarray,
    target_dir: np.ndarray,
) -> np.ndarray:
    """
    Rotate all arm joints as a rigid body around the shoulder so that
    rest_dir aligns with target_dir.

    Returns a copy of joints_body with arm joints updated.
    """
    R = rotation_from_to(rest_dir, target_dir)
    shoulder = joints_body[shoulder_idx]

    result = joints_body.copy()
    for i in arm_indices:
        if i == shoulder_idx:
            continue
        offset = joints_body[i] - shoulder
        result[i] = shoulder + R @ offset
    return result


def is_in_target_space(target_body: np.ndarray, space_cfg: dict) -> bool:
    """Check whether the target point lies inside the configured bounding box."""
    if space_cfg is None:
        return True
    x, y, z = target_body
    return (
        space_cfg["x_min"] <= x <= space_cfg["x_max"]
        and space_cfg["y_min"] <= y <= space_cfg["y_max"]
        and space_cfg["z_min"] <= z <= space_cfg["z_max"]
    )


# ── Main generation ────────────────────────────────────────────────────────────

def generate(config_path: str, dataset_path: str, no_ik: bool = False) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(dataset_path) as f:
        dataset = json.load(f)

    seed = cfg.get("random_seed")
    rng = np.random.default_rng(seed)

    yaw_min = cfg["arm_constraints"]["yaw_min_deg"]
    yaw_max = cfg["arm_constraints"]["yaw_max_deg"]
    pitch_min = cfg["arm_constraints"]["pitch_min_deg"]
    pitch_max = cfg["arm_constraints"]["pitch_max_deg"]
    dist_min = cfg["target_distance"]["min_m"]
    dist_max = cfg["target_distance"]["max_m"]
    space_cfg = cfg.get("target_space")
    n_samples = cfg["n_samples"]
    source_ids = set(cfg.get("source_poses", ["male_left", "female_right"]))

    poses = [p for p in dataset["poses"] if p["source_id"] in source_ids]
    if not poses:
        raise ValueError(f"No poses found for source_poses={list(source_ids)}")

    samples = []
    max_attempts = n_samples * 20  # rejection-sampling budget
    attempts = 0

    while len(samples) < n_samples and attempts < max_attempts:
        attempts += 1
        pose = poses[rng.integers(len(poses))]

        joints_body = np.array(pose["joints_body_frame"])
        shoulder_idx = pose["shoulder_joint_index"]
        arm_indices = pose["arm_joint_indices"]
        rest_dir = np.array(pose["rest_pointing_direction"])
        pointing_arm = pose["pointing_arm"]

        # Sample angle and distance
        yaw = float(rng.uniform(yaw_min, yaw_max))
        pitch = float(rng.uniform(pitch_min, pitch_max))
        dist = float(rng.uniform(dist_min, dist_max))

        target_dir = yaw_pitch_to_direction(yaw, pitch, pointing_arm)
        target_body = joints_body[shoulder_idx] + dist * target_dir

        if not is_in_target_space(target_body, space_cfg):
            continue

        new_joints = joints_body if no_ik else apply_rigid_ik(
            joints_body, arm_indices, shoulder_idx, rest_dir, target_dir
        )

        samples.append({
            "sample_id": len(samples),
            "source_id": pose["source_id"],
            "pointing_arm": pointing_arm,
            "yaw_deg": round(yaw, 3),
            "pitch_deg": round(pitch, 3),
            "target_distance_m": round(dist, 4),
            "target_body_pos": [round(v, 5) for v in target_body.tolist()],
            "shoulder_body_pos": [round(v, 5) for v in joints_body[shoulder_idx].tolist()],
            "joints_body_frame": [[round(v, 5) for v in j] for j in new_joints.tolist()],
            "arm_joint_indices": arm_indices,
        })

    if len(samples) < n_samples:
        print(
            f"Warning: generated only {len(samples)}/{n_samples} samples "
            f"after {attempts} attempts (check target_space constraints)"
        )

    out = {
        "coordinate_system": {
            "origin": "hip_center",
            "x_axis": "anatomical LEFT",
            "y_axis": "UP",
            "z_axis": "person FORWARD",
        },
        "n_samples": len(samples),
        "samples": samples,
    }

    out_path = Path(config_path).parent / cfg["output_file"]
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {len(samples)} samples → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default="dataset_poses.json")
    parser.add_argument("--no-ik", action="store_true",
                        help="skip IK — output rest-pose skeleton for every sample")
    args = parser.parse_args()
    generate(args.config, args.dataset, no_ik=args.no_ik)
