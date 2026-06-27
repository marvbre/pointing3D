"""PointingPredictor — load a checkpoint and run inference.

Usage
-----
    from pointing3d_module import PointingPredictor

    p = PointingPredictor("best_pointing_3d_sam3d.pt")
    result = p.predict(
        kpts=kpts70_world,          # (70, 3) world-space skeleton, hip-relative
        drone_enu=drone_enu_abs,    # (3,)  absolute drone ENU [m]
        gimbal_pitch_deg=-30.0,
        cam2world=cam2world_3x3,    # (3, 3)
        hip_world=hip_world,        # (3,)  hip centre in world [m]
    )
    print(result)
    # PredictionResult(mode='3d', skeleton='sam3d',
    #                  value=array([dx, dy]),   # metres, hip-relative
    #                  heatmap=None)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ._models import PointingTransformer, PointingHeatmapModel
from ._features import build_drone_vector

# Image resolution assumed during training
_IMG_W, _IMG_H = 1920.0, 1080.0

# SAM3D arm joint indices in MHR70 order
_SAM3D_ARM = dict(lsh=5, lwr=62, rsh=6, rwr=41)
# flypose arm joint indices in H36M-17 order
_FLYPOSE_ARM = dict(lsh=11, lwr=13, rsh=14, rwr=16)
# Hip joint indices (MHR70)
_SAM3D_LHIP, _SAM3D_RHIP = 9, 10
# Hip joint index (H36M-17)
_FLYPOSE_HIP = 0


@dataclass
class PredictionResult:
    """Result returned by PointingPredictor.predict().

    Attributes:
        mode:      "3d" or "2d" — training mode of the loaded model
        skeleton:  "sam3d" or "flypose"
        value:     (2,) float32 numpy array.
                     - mode="3d": world XY displacement from hip, in metres.
                       Add to hip_world[:2] to get absolute ground-plane coords.
                     - mode="2d": hip-relative normalised pixel offset.
                       Multiply by [IMG_W, IMG_H] and add hip_px to get pixels.
        heatmap:   (64, 64) float32 logit heatmap if arch=cnn, else None.
                   Apply softmax to visualise confidence distribution.
    """
    mode:     str
    skeleton: str
    value:    np.ndarray       # (2,)
    heatmap:  Optional[np.ndarray]   # (64, 64) or None


class PointingPredictor:
    """Load a pointing checkpoint and run single-frame inference.

    The checkpoint stores the mode/skeleton/arch metadata, so no architecture
    arguments are needed — just the path to the .pt file.

    Args:
        checkpoint_path: path to a .pt file saved by train_pointing.py
        device:          "cuda", "cpu", or a torch.device.  Defaults to CUDA
                         if available, else CPU.
    """

    def __init__(self, checkpoint_path: str | Path,
                 device: str | torch.device | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        self.mode     = ckpt["mode"]       # "3d" | "2d"
        self.skeleton = ckpt["skeleton"]   # "sam3d" | "flypose"
        self.arch     = ckpt["arch"]       # "transformer" | "cnn"

        n_joints, joint_dim, drone_dim = self._dims()
        self.model = self._build_model(n_joints, joint_dim, drone_dim)

        # grid_x / grid_y are registered buffers whose checkpoint copies may be
        # non-contiguous (meshgrid artefact); skip them and let the buffers
        # that were created in __init__ stand.
        sd = {k: v for k, v in ckpt["state_dict"].items()
              if k not in ("grid_x", "grid_y")}
        self.model.load_state_dict(sd, strict=False)
        self.model.to(self.device).eval()

    # ── public API ────────────────────────────────────────────────────────────

    def predict(self,
                kpts: np.ndarray,
                drone_enu: np.ndarray,
                gimbal_pitch_deg: float,
                cam2world: np.ndarray,
                *,
                hip_world: np.ndarray | None = None,
                hip_px: np.ndarray | None = None,
                arm3d_cam: np.ndarray | None = None,
                img_w: float = _IMG_W,
                img_h: float = _IMG_H) -> PredictionResult:
        """Run one forward pass and return the predicted pointing target.

        Which keyword arguments are required depends on the model's mode and
        skeleton — see the per-mode sections below.

        Args:
            kpts:
                **3D mode** — (70, 3) float32 array.
                  World-space SAM3D joints in MHR70 order.  Must already be
                  hip-relative (subtract hip_world from every joint before passing).
                  Hip centre = (kpts[9] + kpts[10]) / 2 should equal [0, 0, 0].

                **2D sam3d mode** — (70, 2) float32 array.
                  Raw pixel positions of the 70 SAM3D joints (MHR70 order).
                  Hip-centering and normalisation are done inside this method.

                **2D flypose mode** — (17, 2) float32 array.
                  Raw pixel positions of the 17 H36M joints (joint 0 = hip).
                  Hip-centering and normalisation are done inside this method.

            drone_enu:        (3,) float32.  Absolute drone ENU position [metres].
            gimbal_pitch_deg: float.  Gimbal pitch in degrees (typically −90..0).
            cam2world:        (3, 3) float32.  Camera-to-world rotation matrix.

            hip_world:  (3,) float32 — **required for mode="3d"**.
                        World-space position of the hip centre [metres].
                        Used to compute the drone-hip offset (drone_enu - hip_world).

            hip_px:     (2,) float32 — *optional for mode="2d"* (auto-computed if None).
                        Pixel position [u, v] of the hip centre in the image.
                        For sam3d: auto-computed as mean of joints 9 and 10.
                        For flypose: auto-computed as joint 0.

            arm3d_cam:  (4, 3) float32 — **required for skeleton="sam3d", mode="2d"**.
                        Camera-space 3D positions of [lsh, lwr, rsh, rwr] arm joints
                        (MHR70 indices 5, 62, 6, 41), absolute (not hip-relative).
                        These come from SAM3D's pred_keypoints_3d output.

            img_w, img_h: image resolution (default 1920×1080).  Only needed if
                          your footage is not 1920×1080.

        Returns:
            PredictionResult with:
              .value   — (2,) numpy array:
                           mode="3d": world-XY displacement from hip [metres].
                                      → abs target XY = hip_world[:2] + result.value
                           mode="2d": hip-relative normalised offset.
                                      → pixel target = hip_px + result.value * [W, H]
              .heatmap — (64, 64) float32 logit heatmap (CNN only), else None
              .mode, .skeleton — echo of the loaded model's training config
        """
        skel_t, drone_t = self._preprocess(
            kpts, drone_enu, gimbal_pitch_deg, cam2world,
            hip_world=hip_world, hip_px=hip_px, arm3d_cam=arm3d_cam,
            img_w=img_w, img_h=img_h,
        )

        heatmap_np = None
        with torch.no_grad():
            if self.arch == "cnn":
                pred, heatmap_np = self._forward_cnn(skel_t, drone_t)
            else:
                pred = self.model(skel_t, drone_t)[0].cpu().numpy()

        return PredictionResult(
            mode=self.mode, skeleton=self.skeleton,
            value=pred.astype(np.float32),
            heatmap=heatmap_np,
        )

    # ── internal helpers ──────────────────────────────────────────────────────

    def _dims(self):
        if self.skeleton == "sam3d" and self.mode == "3d":
            return 70, 3, 13
        if self.skeleton == "sam3d" and self.mode == "2d":
            return 70, 2, 25
        if self.skeleton == "flypose" and self.mode == "2d":
            return 17, 2, 17
        raise ValueError(f"Unsupported combination: {self.skeleton}/{self.mode}")

    def _build_model(self, n_joints, joint_dim, drone_dim):
        if self.arch == "cnn":
            return PointingHeatmapModel(
                n_joints=n_joints, joint_dim=joint_dim, drone_dim=drone_dim,
                d_model=64, nhead=4, num_layers=3, dropout=0.2,
                grid_lo=-0.5, grid_hi=0.5,
            )
        return PointingTransformer(
            n_joints=n_joints, joint_dim=joint_dim, drone_dim=drone_dim,
            d_model=64, nhead=4, num_layers=3, dropout=0.1, out_dim=2,
        )

    def _preprocess(self, kpts, drone_enu, pitch_deg, cam2world,
                    hip_world, hip_px, arm3d_cam, img_w, img_h):
        norm_2d = np.array([img_w, img_h], dtype=np.float32)

        if self.mode == "3d":
            skel = kpts.astype(np.float32)   # already hip-relative
        elif self.skeleton == "sam3d":
            if hip_px is None:
                hip_px = (kpts[_SAM3D_LHIP] + kpts[_SAM3D_RHIP]) / 2.0
            skel = ((kpts - hip_px) / norm_2d).astype(np.float32)
        else:   # flypose
            if hip_px is None:
                hip_px = kpts[_FLYPOSE_HIP].copy()
            skel = ((kpts - hip_px) / norm_2d).astype(np.float32)

        arm_idx = _SAM3D_ARM if self.skeleton == "sam3d" else _FLYPOSE_ARM
        drone_v = build_drone_vector(
            drone_enu_abs    = drone_enu,
            gimbal_pitch_deg = pitch_deg,
            cam2world        = cam2world,
            mode             = self.mode,
            skeleton         = self.skeleton,
            hip_world        = hip_world,
            kpts_norm        = skel if self.mode == "2d" else None,
            hip_px           = np.asarray(hip_px, np.float32) if hip_px is not None else None,
            arm3d_cam        = arm3d_cam,
            arm_indices      = arm_idx if self.mode == "2d" else None,
        )

        skel_t  = torch.from_numpy(skel[None]).to(self.device)      # (1, N, D)
        drone_t = torch.from_numpy(drone_v[None]).to(self.device)   # (1, drone_dim)
        return skel_t, drone_t

    def _forward_cnn(self, skel_t, drone_t):
        """Run heatmap model and return (pred_np, heatmap_np)."""
        m = self.model
        G = m.GRID
        B = 1

        feat    = m.norm(m._encode(skel_t, drone_t))
        sp      = m.spatial_proj(feat).view(B, -1, G // 16, G // 16)
        hm      = m.decoder(sp)[:, 0]                       # (1, 64, 64)

        weights = torch.softmax(hm.reshape(B, -1), dim=-1).view(B, G, G)
        pred_x  = (weights * m.grid_x).sum(dim=(-2, -1))
        pred_y  = (weights * m.grid_y).sum(dim=(-2, -1))
        pred    = torch.stack([pred_x, pred_y], dim=-1)[0].cpu().numpy()

        return pred, hm[0].cpu().numpy()
