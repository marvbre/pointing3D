"""
Extract MHR70 keypoints from AI-generated GLB body models using trimesh.

The GLB files contain 88 sphere joints and 85 cylinder bones. We:
  1. Load with trimesh to get world-space sphere centres.
  2. Convert to body frame: origin = j0 (hip), +X=LEFT, +Y=UP, +Z=FORWARD.
     (GLTF world in these files has +Y=DOWN and +Z=BACKWARD, so we flip both.)
  3. Identify the two hand clusters and both shoulders spatially.
  4. Walk the bone topology to extract wrist hubs and 5 finger chains per hand.
  5. Sort finger chains into thumb→pinky order by angular position in the hand plane.
  6. Assign remaining body joints (head, hips, legs) by spatial nearest-neighbour
     to reference anatomical positions.
  7. Interpolate elbow positions (no explicit elbow sphere in these GLBs).
  8. Output 70 MHR70-format keypoints per pose → dataset_poses.json.
"""

from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import trimesh

# ── MHR70 index constants ─────────────────────────────────────────────────────

MHR70_L_SHOULDER = 5
MHR70_R_SHOULDER = 6
MHR70_L_ELBOW    = 7
MHR70_R_ELBOW    = 8
MHR70_L_WRIST    = 62
MHR70_R_WRIST    = 41

MHR70_L_FINGERS  = list(range(42, 62))   # 42-61  (thumb4..pinky_third_joint)
MHR70_R_FINGERS  = list(range(21, 41))   # 21-40

# Pointing arm → (shoulder_idx, elbow_idx, wrist_idx, finger_indices)
MHR70_ARM = {
    "left":  (MHR70_L_SHOULDER, MHR70_L_ELBOW, MHR70_L_WRIST, MHR70_L_FINGERS),
    "right": (MHR70_R_SHOULDER, MHR70_R_ELBOW, MHR70_R_WRIST, MHR70_R_FINGERS),
}

# All arm indices that move during IK (shoulder is the pivot, excluded here)
MHR70_ARM_IK_INDICES = {
    "left":  [MHR70_L_ELBOW] + MHR70_L_FINGERS + [MHR70_L_WRIST,
               63, 65, 67],   # olecranon, cubital_fossa, acromion (left)
    "right": [MHR70_R_ELBOW] + MHR70_R_FINGERS + [MHR70_R_WRIST,
               64, 66, 68],   # right equivalents
}

# MHR70 skeleton link pairs for visualisation
MHR70_SKELETON_LINKS = [
    # Legs
    (13, 11), (11, 9), (14, 12), (12, 10), (9, 10),
    # Torso
    (5, 9), (6, 10), (5, 6),
    # Arms (upper arm sticks)
    (5, 7), (7, 62), (6, 8), (8, 41),
    # Face
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    # Feet
    (13, 15), (13, 16), (13, 17), (14, 18), (14, 19), (14, 20),
    # Left fingers (wrist=62 → base → tip, using MHR70 base/tip order)
    (62, 45), (45, 44), (44, 43), (43, 42),
    (62, 49), (49, 48), (48, 47), (47, 46),
    (62, 53), (53, 52), (52, 51), (51, 50),
    (62, 57), (57, 56), (56, 55), (55, 54),
    (62, 61), (61, 60), (60, 59), (59, 58),
    # Right fingers (wrist=41)
    (41, 24), (24, 23), (23, 22), (22, 21),
    (41, 28), (28, 27), (27, 26), (26, 25),
    (41, 32), (32, 31), (31, 30), (30, 29),
    (41, 36), (36, 35), (35, 34), (34, 33),
    (41, 40), (40, 39), (39, 38), (38, 37),
    # Extra landmarks
    (67, 5), (68, 6), (69, 5), (69, 6),
]

# Body joints (non-arm) for the visualiser
_ARM_INDICES_BOTH = (
    set(MHR70_ARM_IK_INDICES["left"])  | {MHR70_L_SHOULDER} |
    set(MHR70_ARM_IK_INDICES["right"]) | {MHR70_R_SHOULDER}
)
MHR70_BODY_LINKS = [p for p in MHR70_SKELETON_LINKS if not (p[0] in _ARM_INDICES_BOTH or p[1] in _ARM_INDICES_BOTH)]


# ── GLB loading ───────────────────────────────────────────────────────────────

def extract_sphere_body_frame(glb_path: str) -> np.ndarray:
    """
    Return (88, 3) sphere joint positions in body frame via trimesh.

    GLTF world frame for these GLBs: +Y=DOWN, +Z=BACKWARD.
    Body frame conversion: body = (world - j0_world) * [1, -1, -1]
    so that +X=LEFT, +Y=UP, +Z=FORWARD.
    """
    scene = trimesh.load(glb_path)
    sphere_world = {}
    for name in scene.graph.nodes_geometry:
        try:
            nid = int(name)
        except ValueError:
            continue
        if 87 <= nid <= 174:
            T, _ = scene.graph[name]
            sphere_world[nid - 87] = T[:3, 3]

    n = len(sphere_world)
    positions = np.array([sphere_world[i] for i in range(n)], dtype=float)
    j0_world = positions[0]
    return (positions - j0_world) * np.array([1.0, -1.0, -1.0])


def extract_cylinder_connections(glb_path: str, sphere_bf: np.ndarray) -> list:
    """
    Match the 85 cylinder bone meshes to sphere-joint pairs using cylinder
    world-centre and world-axis, converted to body frame for matching.

    Returns sorted list of unique (i, j) pairs (i < j).
    """
    scene = trimesh.load(glb_path)
    T0, _ = scene.graph["87"]
    j0_world = T0[:3, 3]
    flip = np.array([1.0, -1.0, -1.0])

    def to_bf(w):
        return (w - j0_world) * flip

    connections = set()
    for name in scene.graph.nodes_geometry:
        try:
            nid = int(name)
        except ValueError:
            continue
        if not (1 <= nid <= 85):
            continue

        T, _ = scene.graph[name]
        cyl_center = to_bf(T[:3, 3])
        cyl_axis   = T[:3, 1] * flip           # local Y-axis → body frame
        cyl_len    = np.linalg.norm(cyl_axis) + 1e-9

        best_score, best_i, best_j = 1e9, -1, -1
        for i in range(len(sphere_bf)):
            for j in range(i + 1, len(sphere_bf)):
                pA, pB = sphere_bf[i], sphere_bf[j]
                d = np.linalg.norm(pB - pA)
                if d < 0.01:
                    continue
                mid     = (pA + pB) / 2.0
                dir_AB  = (pB - pA) / d
                mid_dist = np.linalg.norm(mid - cyl_center)
                align    = 1.0 - abs(np.dot(dir_AB, cyl_axis / cyl_len))
                score    = mid_dist + 0.05 * align
                if score < best_score:
                    best_score, best_i, best_j = score, i, j

        if best_score < 0.06:
            connections.add((min(best_i, best_j), max(best_i, best_j)))

    return sorted(connections)


# ── Hand cluster detection ────────────────────────────────────────────────────

def find_hand_clusters(body_frame: np.ndarray):
    """
    Identify left and right hand clusters in the body frame.

    Left  arm: X > +0.35 (arm extended to the person's left)
    Right arm: X < -0.30, or — if the right arm rests behind the body —
               Z < -0.10 with |X| < 0.20 and Y in [-0.10, 0.25].
    """
    left_mask  = body_frame[:, 0] >  0.35
    right_mask = body_frame[:, 0] < -0.30

    left_cluster  = [i for i in range(len(body_frame)) if left_mask[i]]
    right_cluster = [i for i in range(len(body_frame)) if right_mask[i]]

    if len(right_cluster) < 10:
        behind_mask = (
            (body_frame[:, 2] < -0.10) &
            (np.abs(body_frame[:, 0]) < 0.20) &
            (body_frame[:, 1] > -0.10) &
            (body_frame[:, 1] <  0.25)
        )
        right_cluster = [i for i in range(len(body_frame)) if behind_mask[i]]

    return left_cluster, right_cluster


# ── Wrist + finger chain extraction ──────────────────────────────────────────

def find_wrist_and_chains(
    hand_cluster: list,
    shoulder_pos: np.ndarray,
    body_frame: np.ndarray,
    bone_connections: list,
) -> tuple:
    """
    Within the hand cluster, find the wrist hub (highest-degree node in the
    intra-hand bone graph) and extract up to 5 finger chains from it.

    Each chain is ordered [base_joint, ..., tip_joint].
    Returns (wrist_idx, list_of_chains).
    """
    hand_set = set(hand_cluster)
    adj: dict = defaultdict(set)
    for a, b in bone_connections:
        if a in hand_set and b in hand_set:
            adj[a].add(b)
            adj[b].add(a)

    if not adj:
        wrist = min(hand_cluster,
                    key=lambda i: np.linalg.norm(body_frame[i] - shoulder_pos))
        return wrist, []

    # Wrist = node most connected within the hand (typically degree 5)
    wrist = max(hand_set, key=lambda i: len(adj[i]))

    chains = []
    for base in sorted(adj[wrist]):
        chain = [base]
        prev = wrist
        for _ in range(3):
            nbs = [n for n in adj[chain[-1]] if n != prev]
            if not nbs:
                break
            chain.append(nbs[0])
            prev = chain[-2]
        chains.append(chain)

    return wrist, chains


def sort_chains_thumb_to_pinky(
    chains: list,
    wrist_pos: np.ndarray,
    shoulder_pos: np.ndarray,
    body_frame: np.ndarray,
    side: str,
) -> list:
    """
    Sort finger chains into anatomical thumb→pinky order using the angular
    position of each chain's TIP in the plane perpendicular to the arm axis.

    For the LEFT arm the angular sweep goes counter-clockwise (thumb at one end,
    pinky at the other) when viewed from the arm tip toward the shoulder.
    For the RIGHT arm the sweep is reversed.
    """
    if not chains:
        return chains

    arm_dir = wrist_pos - shoulder_pos
    arm_len = np.linalg.norm(arm_dir)
    if arm_len < 1e-6:
        return chains
    arm_dir /= arm_len

    # Build hand-plane basis orthogonal to arm direction
    world_up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(arm_dir, world_up)) > 0.9:
        world_up = np.array([0.0, 0.0, 1.0])
    u = np.cross(arm_dir, world_up)
    u /= np.linalg.norm(u) + 1e-9
    v = np.cross(u, arm_dir)
    v /= np.linalg.norm(v) + 1e-9

    def chain_angle(chain):
        tip = body_frame[chain[-1]]
        vec = tip - wrist_pos
        # Remove arm-direction component
        vec -= np.dot(vec, arm_dir) * arm_dir
        return np.arctan2(np.dot(vec, v), np.dot(vec, u))

    sorted_chains = sorted(chains, key=chain_angle)

    # RIGHT arm: reverse so thumb→pinky runs the other way
    if side == "right":
        sorted_chains = sorted_chains[::-1]

    return sorted_chains


def flatten_chains_mhr70(chains: list, body_frame: np.ndarray) -> list:
    """
    Convert up to 5 chains into exactly 20 GLB joint indices in MHR70 order:
    [tip4, ..., base_third_joint] × 5 fingers (thumb first).

    Chains are ordered [base → tip]; MHR70 wants tip=4 first, so we reverse.
    Missing joints are filled by repeating the nearest available joint.
    """
    result = []
    for i in range(5):
        chain = chains[i] if i < len(chains) else []
        # Ensure exactly 4 joints, reversed to tip-first
        chain_rev = list(reversed(chain[:4]))
        while len(chain_rev) < 4:
            chain_rev.append(chain_rev[-1] if chain_rev else 0)
        result.extend(chain_rev)
    return result   # 20 GLB indices


# ── Body joint spatial matching ───────────────────────────────────────────────

def _reference_body_positions(shoulder_h: float) -> dict:
    """
    Approximate body-frame positions for MHR70 body keypoints 0-20 and 69.
    Scaled so that the reference shoulder height (0.42 m) matches the actual.
    """
    s = shoulder_h / 0.42
    return {
        0:  np.array([ 0.00,  0.88,  0.20]) * s,   # nose
        1:  np.array([ 0.05,  0.86,  0.18]) * s,   # left_eye
        2:  np.array([-0.05,  0.86,  0.18]) * s,   # right_eye
        3:  np.array([ 0.10,  0.86,  0.10]) * s,   # left_ear
        4:  np.array([-0.10,  0.86,  0.10]) * s,   # right_ear
        9:  np.array([ 0.09, -0.04,  0.00]) * s,   # left_hip
        10: np.array([-0.09, -0.04,  0.00]) * s,   # right_hip
        11: np.array([ 0.09, -0.44,  0.00]) * s,   # left_knee
        12: np.array([-0.09, -0.44,  0.00]) * s,   # right_knee
        13: np.array([ 0.09, -0.82,  0.00]) * s,   # left_ankle
        14: np.array([-0.09, -0.82,  0.00]) * s,   # right_ankle
        15: np.array([ 0.10, -0.87,  0.08]) * s,   # left_big_toe
        16: np.array([ 0.12, -0.87,  0.04]) * s,   # left_small_toe
        17: np.array([ 0.09, -0.87, -0.05]) * s,   # left_heel
        18: np.array([-0.10, -0.87,  0.08]) * s,   # right_big_toe
        19: np.array([-0.12, -0.87,  0.04]) * s,   # right_small_toe
        20: np.array([-0.09, -0.87, -0.05]) * s,   # right_heel
        69: np.array([ 0.00,  0.60,  0.08]) * s,   # neck
    }


def assign_body_joints(
    body_frame: np.ndarray,
    excluded: set,
    shoulder_h: float,
) -> dict:
    """
    Match MHR70 body keypoints (0-4, 9-20, 69) to the nearest available GLB
    sphere not already assigned.

    Returns {mhr70_idx: body_frame_pos}.
    """
    refs = _reference_body_positions(shoulder_h)
    candidates = [i for i in range(len(body_frame)) if i not in excluded]
    assigned: dict = {}
    used: set = set()

    for mhr_idx in sorted(refs):
        if not candidates:
            break
        ref_pos = refs[mhr_idx]
        avail = [i for i in candidates if i not in used]
        if not avail:
            avail = candidates
        best = min(avail, key=lambda i: np.linalg.norm(body_frame[i] - ref_pos))
        assigned[mhr_idx] = body_frame[best]
        used.add(best)

    return assigned


# ── MHR70 keypoint assembly ───────────────────────────────────────────────────

def build_mhr70_keypoints(
    body_frame: np.ndarray,
    bone_connections: list,
    pointing_arm: str,
) -> np.ndarray:
    """
    Assemble 70 MHR70 keypoints (body frame, shape (70, 3)) from the 88 GLB
    sphere positions and their bone topology.
    """
    kpts = np.zeros((70, 3), dtype=float)

    # ── Identify hand clusters ────────────────────────────────────────────
    left_cluster, right_cluster = find_hand_clusters(body_frame)

    # ── Left shoulder (j2) and right shoulder (j9) ───────────────────────
    l_shoulder_glb = 2
    r_shoulder_glb = 9
    kpts[MHR70_L_SHOULDER] = body_frame[l_shoulder_glb]
    kpts[MHR70_R_SHOULDER] = body_frame[r_shoulder_glb]

    # ── Left hand: wrist + 5 finger chains ───────────────────────────────
    l_wrist_glb, l_chains = find_wrist_and_chains(
        left_cluster, body_frame[l_shoulder_glb], body_frame, bone_connections
    )
    l_chains_sorted = sort_chains_thumb_to_pinky(
        l_chains, body_frame[l_wrist_glb], body_frame[l_shoulder_glb],
        body_frame, side="left"
    )
    l_finger_glb = flatten_chains_mhr70(l_chains_sorted, body_frame)

    kpts[MHR70_L_WRIST] = body_frame[l_wrist_glb]
    for i, glb_idx in enumerate(l_finger_glb):
        kpts[MHR70_L_FINGERS[i]] = body_frame[glb_idx]

    # ── Right hand: wrist + 5 finger chains ──────────────────────────────
    r_wrist_glb, r_chains = find_wrist_and_chains(
        right_cluster, body_frame[r_shoulder_glb], body_frame, bone_connections
    )
    r_chains_sorted = sort_chains_thumb_to_pinky(
        r_chains, body_frame[r_wrist_glb], body_frame[r_shoulder_glb],
        body_frame, side="right"
    )
    r_finger_glb = flatten_chains_mhr70(r_chains_sorted, body_frame)

    kpts[MHR70_R_WRIST] = body_frame[r_wrist_glb]
    for i, glb_idx in enumerate(r_finger_glb):
        kpts[MHR70_R_FINGERS[i]] = body_frame[glb_idx]

    # ── Elbows: interpolated at 45 % along shoulder → wrist ──────────────
    kpts[MHR70_L_ELBOW] = (kpts[MHR70_L_SHOULDER] +
                            0.45 * (kpts[MHR70_L_WRIST] - kpts[MHR70_L_SHOULDER]))
    kpts[MHR70_R_ELBOW] = (kpts[MHR70_R_SHOULDER] +
                            0.45 * (kpts[MHR70_R_WRIST] - kpts[MHR70_R_SHOULDER]))

    # ── Extra arm landmarks (63-68) ───────────────────────────────────────
    kpts[63] = kpts[MHR70_L_ELBOW]                               # left_olecranon
    kpts[64] = kpts[MHR70_R_ELBOW]                               # right_olecranon
    kpts[65] = kpts[MHR70_L_ELBOW]                               # left_cubital_fossa
    kpts[66] = kpts[MHR70_R_ELBOW]                               # right_cubital_fossa
    kpts[67] = kpts[MHR70_L_SHOULDER] + np.array([0.02, 0.05, 0.0])   # left_acromion
    kpts[68] = kpts[MHR70_R_SHOULDER] + np.array([-0.02, 0.05, 0.0])  # right_acromion

    # ── Body joints (head, hips, legs) by spatial nearest-neighbour ──────
    excluded = (set(left_cluster) | set(right_cluster) |
                {l_shoulder_glb, r_shoulder_glb})
    shoulder_h = float(body_frame[l_shoulder_glb][1])
    body_assigned = assign_body_joints(body_frame, excluded, shoulder_h)
    for mhr_idx, pos in body_assigned.items():
        kpts[mhr_idx] = pos

    return kpts


# ── Rest direction + arm metadata ─────────────────────────────────────────────

def compute_rest_direction(kpts: np.ndarray, pointing_arm: str) -> list:
    """Unit vector from shoulder toward the hand-cluster centroid (MHR70 frame)."""
    sh_idx, _, w_idx, finger_idxs = MHR70_ARM[pointing_arm]
    hand_positions = kpts[[w_idx] + finger_idxs]
    centroid = hand_positions.mean(axis=0)
    direction = centroid - kpts[sh_idx]
    return (direction / (np.linalg.norm(direction) + 1e-9)).tolist()


# ── Main per-GLB processor ────────────────────────────────────────────────────

def process_glb(glb_path: str, pointing_arm: str, source_id: str) -> dict:
    print(f"  Loading {Path(glb_path).name} via trimesh …", flush=True)
    body_frame = extract_sphere_body_frame(glb_path)

    print(f"  Extracting bone connections …", flush=True)
    bone_connections = extract_cylinder_connections(glb_path, body_frame)

    print(f"  Building MHR70 keypoints …", flush=True)
    kpts = build_mhr70_keypoints(body_frame, bone_connections, pointing_arm)

    rest_dir = compute_rest_direction(kpts, pointing_arm)

    sh_idx, el_idx, w_idx, finger_idxs = MHR70_ARM[pointing_arm]
    arm_ik_indices = MHR70_ARM_IK_INDICES[pointing_arm]
    shoulder_pos = kpts[sh_idx].tolist()
    wrist_pos    = kpts[w_idx]
    arm_length   = float(np.linalg.norm(wrist_pos - kpts[sh_idx]))

    # Skeleton links split into body (grey) and arm (blue) for the visualiser
    arm_idx_set = set(arm_ik_indices) | {sh_idx}
    body_links = [list(p) for p in MHR70_SKELETON_LINKS
                  if p[0] not in arm_idx_set and p[1] not in arm_idx_set]
    arm_links  = [list(p) for p in MHR70_SKELETON_LINKS
                  if p[0] in arm_idx_set or  p[1] in arm_idx_set]

    return {
        "source_id":               source_id,
        "glb_file":                str(Path(glb_path).name),
        "pointing_arm":            pointing_arm,
        "coordinate_system": {
            "origin":  "hip_center (GLB sphere j0)",
            "x_axis":  "anatomical LEFT (+X)",
            "y_axis":  "UP (+Y toward head)",
            "z_axis":  "person FORWARD (+Z toward camera)",
        },
        "n_keypoints":             70,
        "keypoint_format":         "MHR70",
        "shoulder_joint_index":    sh_idx,
        "shoulder_body_pos":       shoulder_pos,
        "arm_joint_indices":       arm_ik_indices,
        "rest_pointing_direction": rest_dir,
        "arm_length_m":            round(arm_length, 4),
        "joints_body_frame":       kpts.tolist(),   # (70, 3) in MHR70 order
        "bone_connections":        [[int(a), int(b)] for a, b in bone_connections],
        "body_connections":        body_links,
        "arm_connections":         arm_links,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    out_dir = Path(__file__).parent
    sources = [
        ("ai_generated_pointing_people/person_0.glb",        "left",  "male_left"),
        ("ai_generated_pointing_people/person_0_female.glb", "right", "female_right"),
    ]

    dataset: dict = {"poses": []}
    for glb_rel, arm, sid in sources:
        glb_path = out_dir / glb_rel
        print(f"\nProcessing {glb_path.name} ({arm} arm) …")
        entry = process_glb(str(glb_path), arm, sid)
        sh  = entry["shoulder_body_pos"]
        rd  = entry["rest_pointing_direction"]
        print(f"  shoulder (body): ({sh[0]:.3f}, {sh[1]:.3f}, {sh[2]:.3f})")
        print(f"  rest direction:  ({rd[0]:.3f}, {rd[1]:.3f}, {rd[2]:.3f})")
        print(f"  arm IK joints:   {len(entry['arm_joint_indices'])} (MHR70 indices)")
        dataset["poses"].append(entry)

    out_path = out_dir / "dataset_poses.json"
    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
