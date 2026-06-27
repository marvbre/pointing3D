"""
Visualize pointing samples in 3-D using the actual skeleton bone connections
extracted from the GLB cylinder meshes.

For each displayed sample:
  - Grey sticks: body skeleton (from bone_connections in dataset_poses.json)
  - Blue sticks: arm — shoulder-to-wrist line + all finger chains
  - Red sphere:  target point
  - Dashed red:  shoulder → target ray

Usage:
    python visualize_samples.py [--samples pointing_samples.json]
                                [--dataset dataset_poses.json]
                                [--n N]               # samples to show in grid
                                [--source SOURCE_ID]  # e.g. male_left
                                [--overview]          # target cloud instead of grid
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def _seg(joints, i, j):
    """Return one [start, end] segment between joints i and j."""
    return [joints[i].tolist(), joints[j].tolist()]


def draw_skeleton(ax, joints: np.ndarray, pose_meta: dict, alpha_body=0.65):
    """
    Draw the full skeleton using the bone connections stored in dataset_poses.json.

    Body bones → grey; arm bones → blue (shoulder→wrist line + finger chains).
    """
    arm_set = set(pose_meta["arm_joint_indices"])
    shoulder_idx = pose_meta["shoulder_joint_index"]

    # ── Body bones (grey) ────────────────────────────────────────────────
    body_segs = [
        _seg(joints, a, b)
        for (a, b) in pose_meta["body_connections"]
        if a < len(joints) and b < len(joints)
    ]
    if body_segs:
        ax.add_collection3d(
            Line3DCollection(
                [[[s[0][0], s[0][2], s[0][1]], [s[1][0], s[1][2], s[1][1]]] for s in body_segs],
                colors=[(0.5, 0.5, 0.5, alpha_body)],
                linewidths=1.4,
            )
        )

    # ── Arm: shoulder → wrist (direct line) ──────────────────────────────
    # Find the wrist as the arm joint with the smallest X deviation from shoulder
    # that is NOT the shoulder itself. Fall back to the arm joint nearest the shoulder.
    non_shoulder_arm = [i for i in pose_meta["arm_joint_indices"] if i != shoulder_idx]
    wrist_idx = min(
        non_shoulder_arm,
        key=lambda i: float(np.linalg.norm(joints[i] - joints[shoulder_idx])),
    )
    # Draw shoulder → wrist
    arm_segs = [_seg(joints, shoulder_idx, wrist_idx)]

    # ── Arm: finger chains from wrist outward (from arm_connections) ─────
    for (a, b) in pose_meta["arm_connections"]:
        if a < len(joints) and b < len(joints):
            # Skip shoulder→face and body→shoulder connections; only draw
            # connections where BOTH endpoints are arm joints beyond shoulder
            if a in arm_set and b in arm_set and a != shoulder_idx and b != shoulder_idx:
                arm_segs.append(_seg(joints, a, b))

    if arm_segs:
        ax.add_collection3d(
            Line3DCollection(
                [[[s[0][0], s[0][2], s[0][1]], [s[1][0], s[1][2], s[1][1]]] for s in arm_segs],
                colors=[(0.2, 0.4, 0.9, 0.85)],
                linewidths=1.8,
            )
        )

    # ── Joint dots ───────────────────────────────────────────────────────
    body_pts = joints[[i for i in range(len(joints)) if i not in arm_set]]
    arm_pts = joints[list(arm_set)]
    if len(body_pts):
        ax.scatter(body_pts[:, 0], body_pts[:, 2], body_pts[:, 1],
                   s=8, c="grey", depthshade=False, zorder=2)
    if len(arm_pts):
        ax.scatter(arm_pts[:, 0], arm_pts[:, 2], arm_pts[:, 1],
                   s=14, c="royalblue", depthshade=False, zorder=3)


def _setup_axes(ax, joints: np.ndarray, target: np.ndarray):
    all_pts = np.vstack([joints, target[None]])
    margin = 0.25
    lo = all_pts.min(axis=0) - margin
    hi = all_pts.max(axis=0) + margin
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[2], hi[2])
    ax.set_zlim(lo[1], hi[1])
    ax.set_xlabel("X (left)", fontsize=6)
    ax.set_ylabel("Z (fwd)", fontsize=6)
    ax.invert_zaxis()
    ax.set_zlabel("Y (up)", fontsize=6)
    ax.tick_params(labelsize=5)
    ax.view_init(elev=15, azim=-60)


def visualize(samples_path, dataset_path, n, source_filter):
    with open(samples_path) as f:
        data = json.load(f)
    with open(dataset_path) as f:
        dataset = json.load(f)

    pose_meta = {p["source_id"]: p for p in dataset["poses"]}

    samples = data["samples"]
    if source_filter:
        samples = [s for s in samples if s["source_id"] == source_filter]
    samples = samples[:n]

    if not samples:
        print("No samples to display.")
        return

    cols = min(4, len(samples))
    rows = (len(samples) + cols - 1) // cols
    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    fig.suptitle(
        "Pointing samples  (X=left · Y=up · Z=forward)",
        fontsize=10,
    )

    for idx, sample in enumerate(samples):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")

        joints = np.array(sample["joints_body_frame"])
        target = np.array(sample["target_body_pos"])
        shoulder = joints[pose_meta[sample["source_id"]]["shoulder_joint_index"]]

        draw_skeleton(ax, joints, pose_meta[sample["source_id"]])

        # Pointing ray
        ax.plot(
            [shoulder[0], target[0]],
            [shoulder[2], target[2]],
            [shoulder[1], target[1]],
            "--", color="red", linewidth=1.2, alpha=0.8,
        )
        ax.scatter(*[[v] for v in [target[0], target[2], target[1]]],
                   s=60, c="red", zorder=5)
        ax.scatter([0], [0], [0], s=30, c="black", marker="x", zorder=5)

        ax.set_title(
            f"#{sample['sample_id']}  {sample['source_id']}\n"
            f"yaw={sample['yaw_deg']:.0f}°  pitch={sample['pitch_deg']:.0f}°  "
            f"d={sample['target_distance_m']:.1f}m",
            fontsize=7,
        )
        _setup_axes(ax, joints, target)

    plt.tight_layout()
    plt.show()


def visualize_overview(samples_path, dataset_path, n, source_filter):
    """Single plot: all target positions as a coloured scatter cloud."""
    with open(samples_path) as f:
        data = json.load(f)
    with open(dataset_path) as f:
        dataset = json.load(f)

    pose_meta_list = {p["source_id"]: p for p in dataset["poses"]}

    samples = data["samples"]
    if source_filter:
        samples = [s for s in samples if s["source_id"] == source_filter]
    samples = samples[:n]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(
        f"Target point cloud — {len(samples)} samples\n"
        "(blue = left arm / orange = right arm)",
        fontsize=10,
    )

    # Draw one rest-pose skeleton for context
    if dataset["poses"]:
        p = dataset["poses"][0]
        joints = np.array(p["joints_body_frame"])
        draw_skeleton(ax, joints, p, alpha_body=0.25)

    targets = np.array([s["target_body_pos"] for s in samples])
    colors = [
        "royalblue" if s["pointing_arm"] == "left" else "darkorange"
        for s in samples
    ]
    ax.scatter(targets[:, 0], targets[:, 2], targets[:, 1],
               c=colors, s=8, alpha=0.35)

    ax.scatter([0], [0], [0], s=60, c="black", marker="x")
    ax.set_xlabel("X (left)")
    ax.set_ylabel("Z (forward)")
    ax.set_zlabel("Y (up)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="pointing_samples.json")
    parser.add_argument("--dataset", default="dataset_poses.json")
    parser.add_argument("--n", type=int, default=8, help="samples shown in grid view")
    parser.add_argument("--source", default=None)
    parser.add_argument("--overview", action="store_true",
                        help="show target cloud instead of per-sample grid")
    args = parser.parse_args()

    if args.overview:
        visualize_overview(
            args.samples, args.dataset,
            n=args.n or 1000, source_filter=args.source,
        )
    else:
        visualize(args.samples, args.dataset, n=args.n, source_filter=args.source)
