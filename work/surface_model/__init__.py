"""Surface-Model: Joint DINOvol ViT + Multi-Scale 3D Decoder + 2-vx Sheet-Instance Embedding."""

from .model import (
    AFFINITY_OFFSETS_ZYX,
    DEFAULT_AFFINITY_SIGMA,
    DEFAULT_EMBED_DIM,
    IGNORE_INST_ID,
    SurfaceModel,
    SurfaceModelConfig,
    compute_13dir_affinities,
    load_surface_model,
    standardise,
)

__all__ = [
    "AFFINITY_OFFSETS_ZYX",
    "DEFAULT_AFFINITY_SIGMA",
    "DEFAULT_EMBED_DIM",
    "IGNORE_INST_ID",
    "SurfaceModel",
    "SurfaceModelConfig",
    "compute_13dir_affinities",
    "load_surface_model",
    "standardise",
]
