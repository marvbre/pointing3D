"""pointing3d_module — standalone inference package for pointing-target prediction.

Public API
----------
    PointingPredictor   load a checkpoint + run inference
    PredictionResult    returned by .predict()

    PointingTransformer     raw model class (3D regression)
    PointingHeatmapModel    raw model class (2D heatmap)
"""
from .predictor import PointingPredictor, PredictionResult
from ._models   import PointingTransformer, PointingHeatmapModel

__all__ = [
    "PointingPredictor",
    "PredictionResult",
    "PointingTransformer",
    "PointingHeatmapModel",
]
