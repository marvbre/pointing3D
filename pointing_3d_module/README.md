# pointing3d_module

Standalone inference module for the Pointing3D pointing-target models.
Copy this folder into any workspace and import it directly — no other files from the training repo are needed.

## Requirements

```
torch >= 2.0
numpy
```

## Files

```
pointing3d_module/
    __init__.py       public API re-exports
    _models.py        PointingTransformer, PointingHeatmapModel (nn.Module)
    _features.py      geometric feature helpers
    predictor.py      PointingPredictor + PredictionResult
    README.md         this file
```

The checkpoint `.pt` files live next to the module folder (or pass absolute paths).

---

## Quick start

```python
from pointing3d_module import PointingPredictor

pred = PointingPredictor("best_pointing_3d_sam3d.pt")
result = pred.predict(
    kpts             = kpts70_world_hip_relative,   # (70, 3)
    drone_enu        = drone_enu_abs,               # (3,)
    gimbal_pitch_deg = -30.0,
    cam2world        = cam2world_3x3,               # (3, 3)
    hip_world        = hip_world,                   # (3,)
)
# result.value is (2,) world-XY displacement from hip in metres
target_xy_world = hip_world[:2] + result.value
```

---

## Available checkpoints

| File | skeleton | mode | arch | Output |
|---|---|---|---|---|
| `best_pointing_3d_sam3d.pt` | sam3d | 3d | transformer | world XY [m], hip-relative |
| `best_pointing_2d_sam3d.pt` | sam3d | 2d | cnn | normalised pixel, hip-relative |
| `best_pointing_2d_flypose.pt` | flypose | 2d | cnn | normalised pixel, hip-relative |

---

## Input / Output specification

### Common inputs (all models)

| Argument | Type | Description |
|---|---|---|
| `drone_enu` | `(3,) float32` | Absolute drone ENU position in metres: [East, North, Up] |
| `gimbal_pitch_deg` | `float` | Gimbal pitch in degrees. Typical range −90 (straight down) to 0 (horizontal). |
| `cam2world` | `(3, 3) float32` | Rotation matrix mapping camera axes to world axes. Row `i` is the world direction of camera axis `i`. |

---

### Model 1 — `best_pointing_3d_sam3d.pt`

**Architecture:** `PointingTransformer` — Pre-LN transformer encoder (3 layers, d=64, 4 heads) + MLP head → direct (2,) regression.

#### Input

**`kpts` — `(70, 3) float32`**  
SAM3D world-space joints in MHR70 order, **hip-relative** (already centred):

```
hip_world = (kpts_raw[9] + kpts_raw[10]) / 2   # MHR70 left hip = 9, right hip = 10
kpts = kpts_raw - hip_world                      # → hip centre at origin
```

All values in metres. The model is rotation-invariant only around Z (yaw),
so the skeleton should be in the same world coordinate frame used during training
(Kabsch-aligned to H36M world anchors, then yaw-corrected).

**`hip_world` — `(3,) float32`** *(required)*  
World-space position of the hip centre before hip-relative centering.
Used to compute `drone_enu_relative = drone_enu - hip_world`.

**Drone state vector (13-dim, built internally):**

| Dim | Value |
|---|---|
| 0–2 | `drone_enu - hip_world` [m] |
| 3 | `gimbal_pitch_deg / 90` |
| 4–12 | `cam2world.flatten()` (row-major) |

#### Output

`result.value` — `(2,) float32`  
World-XY displacement from hip, in metres.

```python
target_xy_world = hip_world[:2] + result.value
```

`result.heatmap` — `None` (transformer outputs a direct regression, no heatmap)

---

### Model 2 — `best_pointing_2d_sam3d.pt`

**Architecture:** `PointingHeatmapModel` — transformer encoder → 4×4 seed → 4× ConvTranspose2d → 64×64 heatmap → soft-argmax → (2,).

#### Input

**`kpts` — `(70, 2) float32`**  
SAM3D 2D pixel positions in MHR70 order, **raw pixel coordinates** [u, v].  
Hip-centering and normalisation are done automatically inside `predict()`.

```
# MHR70 joint order: index 9 = left hip, 10 = right hip
# The predictor computes hip_px = (kpts[9] + kpts[10]) / 2 automatically
```

**`arm3d_cam` — `(4, 3) float32`** *(required)*  
Camera-space 3D positions (absolute, not hip-relative) of the four arm joints,
in MHR70 index order:

```
arm3d_cam[0] = joint  5   (left shoulder)
arm3d_cam[1] = joint 62   (left wrist)
arm3d_cam[2] = joint  6   (right shoulder)
arm3d_cam[3] = joint 41   (right wrist)
```

Source: SAM3D `pred_keypoints_3d` output column, units = metres in camera space.
These are used to compute the 3D arm direction in world space and the ground-plane projection.

**`hip_px` — `(2,) float32`** *(optional)*  
If not supplied, computed as `(kpts[9] + kpts[10]) / 2`.

**Drone state vector (25-dim, built internally):**

| Dim | Value |
|---|---|
| 0–2 | `drone_enu` absolute [m] |
| 3 | `gimbal_pitch_deg / 90` |
| 4–12 | `cam2world.flatten()` |
| 13–16 | `arm_dirs_2d`: L+R shoulder→wrist unit vectors in hip-relative normalised image space |
| 17–22 | `arm_dirs_3d_world`: L+R shoulder→wrist unit vectors in world space (from `arm3d_cam`) |
| 23–24 | `ray_ground_proj`: right-arm ray cast to ground plane (z = −0.9 m hip-relative), projected back to hip-relative normalised image coords |

#### Output

`result.value` — `(2,) float32`  
Hip-relative normalised offset. Convert to pixel coordinates:

```python
target_px = hip_px + result.value * np.array([1920, 1080])
```

`result.heatmap` — `(64, 64) float32`  
Raw logits of the predicted heatmap (before softmax). Useful for visualisation:

```python
import torch, numpy as np
probs = torch.softmax(torch.from_numpy(result.heatmap).flatten(), 0).reshape(64, 64).numpy()
```

---

### Model 3 — `best_pointing_2d_flypose.pt`

**Architecture:** Same `PointingHeatmapModel` as Model 2.

#### Input

**`kpts` — `(17, 2) float32`**  
H36M-17 2D pixel positions in standard H36M joint order.  
Joint 0 is the hip. Hip-centering and normalisation are done automatically.

H36M-17 joint order:
```
 0  Hip (root)
 1  RHip    2  RKnee    3  RFoot
 4  LHip    5  LKnee    6  LFoot
 7  Spine   8  Thorax   9  Neck/Nose  10 Head
11  LShoulder  12 LElbow  13 LWrist
14  RShoulder  15 RElbow  16 RWrist
```

**Drone state vector (17-dim, built internally):**

| Dim | Value |
|---|---|
| 0–2 | `drone_enu` absolute [m] |
| 3 | `gimbal_pitch_deg / 90` |
| 4–12 | `cam2world.flatten()` |
| 13–16 | `arm_dirs_2d`: L+R shoulder→wrist unit vectors in hip-relative normalised image space (joints 11→13 and 14→16) |

No `arm3d_cam` or ground projection — flypose has no reliable depth estimate.

#### Output

Same format as Model 2:

```python
target_px = hip_px + result.value * np.array([1920, 1080])
# hip_px is kpts[0] (auto-computed if hip_px not passed)
```

`result.heatmap` — `(64, 64) float32` raw logits.

---

## Coordinate conventions

| Convention | Value |
|---|---|
| Image size | 1920 × 1080 |
| u axis | right (pixel column) |
| v axis | down (pixel row) |
| World Z | up |
| ENU | East = X, North = Y, Up = Z |
| cam2world row 0 | world direction of camera X (right) |
| cam2world row 1 | world direction of camera Y (up in cam = −v) |
| cam2world row 2 | world direction of camera Z (optical axis) |
| Hip height (ground proj) | 0.90 m above ground |
| DJI intrinsics | fx=1297.2, fy=1121.2, cx=941.4, cy=573.2 |

---

## Extending / retraining

The model classes (`PointingTransformer`, `PointingHeatmapModel`) are pure `nn.Module`s
in `_models.py` with no dependency on the dataset or training code.
To retrain, copy `train_pointing.py` from the original repo and point it at your dataset.
The checkpoint format is:

```python
torch.save({
    "state_dict": model.state_dict(),
    "mode":       "3d" | "2d",
    "skeleton":   "sam3d" | "flypose",
    "arch":       "transformer" | "cnn",
    "epoch":      int,
    "test_dist":  float,
}, path)
```
