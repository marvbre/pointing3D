"""Neural network architectures for pointing-target prediction.

Two model classes, both sharing the same transformer encoder backbone:

  PointingTransformer   — direct regression to a (2,) coordinate
  PointingHeatmapModel  — 64×64 heatmap + soft-argmax → (2,) coordinate

Neither class contains any data-loading or training code; they are pure
nn.Module definitions that can be instantiated and loaded from a checkpoint.
"""
import torch
import torch.nn as nn


class _TransformerBase(nn.Module):
    """Shared transformer encoder backbone.

    Treats the skeleton as a sequence of per-joint tokens plus one drone token.
    Each token is projected to d_model, then summed with a learned type embedding
    to distinguish joint index from the drone token.
    """

    def __init__(self, n_joints: int, joint_dim: int, drone_dim: int,
                 d_model: int, nhead: int, num_layers: int, dropout: float):
        super().__init__()
        self._n_joints  = n_joints
        self.joint_proj = nn.Linear(joint_dim, d_model)
        self.drone_proj = nn.Linear(drone_dim, d_model)
        # n_joints entries for joint types, index n_joints for the drone token
        self.type_emb   = nn.Embedding(n_joints + 1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,     # Pre-LN
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)

    def _encode(self, skel: torch.Tensor, drone: torch.Tensor) -> torch.Tensor:
        """Encode skeleton + drone into a single (B, d_model) vector.

        Args:
            skel:  (B, n_joints, joint_dim)
            drone: (B, drone_dim)

        Returns:
            (B, d_model) — mean-pooled encoder output
        """
        B   = skel.shape[0]
        dev = skel.device

        j_tok = self.joint_proj(skel)
        j_idx = torch.arange(self._n_joints, device=dev).unsqueeze(0).expand(B, -1)
        j_tok = j_tok + self.type_emb(j_idx)

        d_tok = self.drone_proj(drone).unsqueeze(1)
        d_idx = torch.full((B, 1), self._n_joints, dtype=torch.long, device=dev)
        d_tok = d_tok + self.type_emb(d_idx)

        out = self.encoder(torch.cat([d_tok, j_tok], dim=1))  # (B, 1+n_joints, d)
        return out.mean(dim=1)                                 # (B, d_model)


class PointingTransformer(_TransformerBase):
    """Transformer encoder + MLP head → direct (2,) regression.

    Used for 3D mode (skeleton in world space, output in metres).

    Default hyperparameters match the saved checkpoints:
        d_model=64, nhead=4, num_layers=3, dropout=0.1
    """

    def __init__(self, n_joints: int, joint_dim: int, drone_dim: int = 13,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 3,
                 dropout: float = 0.1, out_dim: int = 2):
        super().__init__(n_joints, joint_dim, drone_dim,
                         d_model, nhead, num_layers, dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, skel: torch.Tensor, drone: torch.Tensor) -> torch.Tensor:
        """
        Args:
            skel:  (B, n_joints, joint_dim)  — hip-relative, in metres
            drone: (B, drone_dim)             — 13-dim drone state vector

        Returns:
            (B, 2) — hip-relative world-XY displacement of the predicted target, metres
        """
        return self.head(self._encode(skel, drone))


class PointingHeatmapModel(_TransformerBase):
    """Transformer encoder → 4×4 spatial seed → 4× ConvTranspose2d → 64×64
    heatmap → soft-argmax → (2,) coordinate.

    Used for 2D mode (skeleton in normalised pixel space, output in the same
    normalised space).

    Default hyperparameters match the saved checkpoints:
        d_model=64, nhead=4, num_layers=3, dropout=0.2, grid_lo=-0.5, grid_hi=0.5
    """

    GRID = 64

    def __init__(self, n_joints: int, joint_dim: int, drone_dim: int = 25,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 3,
                 dropout: float = 0.2,
                 grid_lo: float = -0.5, grid_hi: float = 0.5):
        super().__init__(n_joints, joint_dim, drone_dim,
                         d_model, nhead, num_layers, dropout)
        G  = self.GRID
        S0 = G // 16   # = 4  (seed spatial size)
        C0 = 32

        self.norm         = nn.LayerNorm(d_model)
        self.spatial_proj = nn.Linear(d_model, C0 * S0 * S0)
        self.decoder      = nn.Sequential(
            nn.ConvTranspose2d(C0, 32, 2, stride=2), nn.BatchNorm2d(32), nn.GELU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.BatchNorm2d(16), nn.GELU(),
            nn.ConvTranspose2d(16, 8,  2, stride=2), nn.BatchNorm2d(8),  nn.GELU(),
            nn.ConvTranspose2d(8,  1,  2, stride=2),
        )

        half  = (grid_hi - grid_lo) / (2 * G)
        cs    = torch.linspace(grid_lo + half, grid_hi - half, G)
        gy, gx = torch.meshgrid(cs, cs, indexing="ij")
        # .clone() is required: meshgrid tensors share memory and are non-contiguous,
        # which makes load_state_dict fail when copying into them.
        self.register_buffer("grid_x", gx.clone())
        self.register_buffer("grid_y", gy.clone())

    def forward(self, skel: torch.Tensor, drone: torch.Tensor) -> torch.Tensor:
        """
        Args:
            skel:  (B, n_joints, joint_dim)  — hip-relative, normalised by [W, H]
            drone: (B, drone_dim)             — drone state vector (17 or 25-dim)

        Returns:
            (B, 2) — hip-relative normalised target (same scale as skel input)
                     multiply by [IMG_W, IMG_H] and add hip_px to get pixel coords
        """
        G  = self.GRID
        S0 = G // 16
        B  = skel.shape[0]

        feat    = self.norm(self._encode(skel, drone))
        sp      = self.spatial_proj(feat).view(B, -1, S0, S0)
        hm      = self.decoder(sp)[:, 0]                          # (B, G, G)

        weights = torch.softmax(hm.reshape(B, -1), dim=-1).view(B, G, G)
        pred_x  = (weights * self.grid_x).sum(dim=(-2, -1))
        pred_y  = (weights * self.grid_y).sum(dim=(-2, -1))
        return torch.stack([pred_x, pred_y], dim=-1)
