"""Image Processing Pipeline for Noisy Image Enhancement and Edge Detection."""

from .pipeline import (
    PipelineResult,
    canny_edges,
    denoise,
    edge_detection,
    enhance,
    filtering,
    overlay_edges,
    preprocessing,
    run_pipeline,
    segmentation,
    sharpen,
    sobel_edges,
)
from .metrics import evaluate, format_metrics
from .visualization import save_metrics, save_stage_images, show_stages

__all__ = [
    "PipelineResult",
    "preprocessing",
    "denoise",
    "enhance",
    "sharpen",
    "filtering",
    "sobel_edges",
    "canny_edges",
    "edge_detection",
    "segmentation",
    "overlay_edges",
    "run_pipeline",
    "evaluate",
    "format_metrics",
    "show_stages",
    "save_stage_images",
    "save_metrics",
]

__version__ = "1.0.0"
