"""Geometric feature helpers used to build the drone state vector.

These are the same functions used during training and must be applied
identically at inference time to avoid train/inference skew.

All functions work on plain numpy arrays (not tensors) for ease of integration.
"""
import numpy as np

# DJI camera intrinsics (calibrated at 1920×1080)
_FX, _FY, _CX, _CY = 1297.2, 1121.2, 941.4, 573.2

# Assumed hip height above ground for the arm-ray → ground intersection
_HIP_HEIGHT: float = 0.90   # metres


def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, eps)


def arm_dirs_2d(kpts_norm: np.ndarray, lsh: int, lwr: int,
                rsh: int, rwr: int) -> np.ndarray:
    """Normalised shoulder→wrist direction in hip-relative image space.

    Args:
        kpts_norm: (N, 2) skeleton in hip-relative normalised pixel coords
        lsh, lwr:  joint indices for left shoulder and left wrist
        rsh, rwr:  joint indices for right shoulder and right wrist

    Returns:
        (4,) float32 — [left_dx, left_dy, right_dx, right_dy], unit vectors
    """
    d_l = _unit(kpts_norm[lwr] - kpts_norm[lsh])
    d_r = _unit(kpts_norm[rwr] - kpts_norm[rsh])
    return np.concatenate([d_l, d_r]).astype(np.float32)


def arm_dirs_3d_world(arm3d_cam: np.ndarray,
                      cam2world: np.ndarray) -> np.ndarray:
    """Shoulder→wrist unit vectors in world space from camera-space 3D joints.

    Args:
        arm3d_cam: (4, 3) camera-space 3D positions for [lsh, lwr, rsh, rwr]
                   (absolute, not hip-relative; from SAM3D pred_keypoints_3d)
        cam2world: (3, 3) rotation matrix rotating camera axes to world axes

    Returns:
        (6,) float32 — [left_dir(3), right_dir(3)], unit vectors in world space
    """
    dir_l = _unit(cam2world @ _unit(arm3d_cam[1] - arm3d_cam[0]))
    dir_r = _unit(cam2world @ _unit(arm3d_cam[3] - arm3d_cam[2]))
    return np.concatenate([dir_l, dir_r]).astype(np.float32)


def ray_ground_proj(arm_dir_world_right: np.ndarray,
                    drone_enu_abs: np.ndarray,
                    cam2world: np.ndarray,
                    hip_px: np.ndarray,
                    img_w: float = 1920.0,
                    img_h: float = 1080.0) -> np.ndarray:
    """Cast the right-arm ray to the ground plane and project back to image.

    Shoots a ray from the drone hip position in the direction of the right arm
    (world space), intersects it with the ground plane (z = -HIP_HEIGHT in
    hip-centred world), and projects the intersection point back to hip-relative
    normalised image coordinates using the DJI pinhole camera model.

    Returns zeros if the arm is not pointing sufficiently downward or if the
    intersection falls behind the camera.

    Args:
        arm_dir_world_right: (3,) right-arm direction unit vector in world space
                             (the last 3 values of arm_dirs_3d_world output)
        drone_enu_abs:       (3,) absolute drone ENU position [metres]
        cam2world:           (3, 3) cam→world rotation
        hip_px:              (2,) hip pixel position [u, v] in the image
        img_w, img_h:        image dimensions (default 1920×1080)

    Returns:
        (2,) float32 — hip-relative normalised coords of predicted ground hit,
                        or (0, 0) if degenerate
    """
    dz = arm_dir_world_right[2]
    if dz >= -0.05:
        return np.zeros(2, dtype=np.float32)

    t        = -_HIP_HEIGHT / dz
    target_w = arm_dir_world_right * t                    # hip-centred world

    # world2cam = cam2world.T
    target_cam = cam2world.T @ (target_w - drone_enu_abs)
    if target_cam[2] <= 0.5:
        return np.zeros(2, dtype=np.float32)

    u = _FX * target_cam[0] / target_cam[2] + _CX
    v = -_FY * target_cam[1] / target_cam[2] + _CY

    return ((np.array([u, v]) - hip_px) / np.array([img_w, img_h])).astype(np.float32)


def build_drone_vector(drone_enu_abs: np.ndarray,
                       gimbal_pitch_deg: float,
                       cam2world: np.ndarray,
                       mode: str,
                       skeleton: str,
                       kpts_norm: np.ndarray | None = None,
                       hip_world: np.ndarray | None = None,
                       arm3d_cam: np.ndarray | None = None,
                       hip_px: np.ndarray | None = None,
                       arm_indices: dict | None = None) -> np.ndarray:
    """Build the full drone state vector that the model expects.

    This function encapsulates all normalisations and geometric features that
    were applied during training.  Call it once per frame before calling the
    model.

    Args:
        drone_enu_abs:    (3,) absolute drone ENU position [metres]
        gimbal_pitch_deg: gimbal pitch in degrees (negative = looking down)
        cam2world:        (3, 3) camera-to-world rotation matrix
        mode:             "3d" or "2d"
        skeleton:         "sam3d" or "flypose"

        -- required for mode=="3d" --
        hip_world:        (3,) hip centre in world space (for drone_enu offset)

        -- required for mode=="2d" --
        kpts_norm:        (N, 2) hip-relative normalised skeleton (used for 2D arm dirs)
        hip_px:           (2,) hip pixel position [u, v]
        arm_indices:      dict with keys lsh, lwr, rsh, rwr (joint indices)

        -- required for mode=="2d" and skeleton=="sam3d" --
        arm3d_cam:        (4, 3) camera-space 3D joints [lsh, lwr, rsh, rwr]

    Returns:
        float32 numpy array of length:
            13  (mode=3d,  skeleton=sam3d)
            25  (mode=2d,  skeleton=sam3d)
            17  (mode=2d,  skeleton=flypose)
    """
    c2w_flat = cam2world.flatten().astype(np.float32)
    pitch_n  = np.float32(gimbal_pitch_deg / 90.0)

    if mode == "3d":
        assert hip_world is not None, "hip_world required for mode=3d"
        enu_hip = (drone_enu_abs - hip_world).astype(np.float32)
        return np.concatenate([enu_hip, [pitch_n], c2w_flat]).astype(np.float32)

    # ── 2D base (13 features, same for both skeletons) ───────────────────────
    base = np.concatenate([
        drone_enu_abs.astype(np.float32), [pitch_n], c2w_flat
    ]).astype(np.float32)

    assert kpts_norm is not None and hip_px is not None and arm_indices is not None
    ai = arm_indices
    d2d = arm_dirs_2d(kpts_norm, ai["lsh"], ai["lwr"], ai["rsh"], ai["rwr"])

    if skeleton == "sam3d":
        assert arm3d_cam is not None, "arm3d_cam required for sam3d 2D mode"
        d3d = arm_dirs_3d_world(arm3d_cam, cam2world)
        gp  = ray_ground_proj(d3d[3:], drone_enu_abs, cam2world, hip_px)
        return np.concatenate([base, d2d, d3d, gp]).astype(np.float32)

    # flypose
    return np.concatenate([base, d2d]).astype(np.float32)
