"""PHerc0211 Baseline v2 Synthetic 3D Geometric & CT Deformation Augmentation Suite.

Public hook-in API (matches `@surface-trainer` #89 contract):
- `apply_v2_synth_deform(ct_src, pts_src_zyx, nrm_src_xyz, sid_src, rng, *, ignore_mask_src=None, out_side=128, margin=8, config=None, apply_appearance=False) -> Optional[dict]`
- `apply_v2_ct_appearance(ct_128, rng, *, sheet_normal_zyx=None, config=None) -> Tuple[np.ndarray, dict]`
- `apply_ct_degradation(ct_128, rng, *, sheet_normal_zyx=None, config=None) -> np.ndarray`
"""
from .deformations import (
    CTAppearanceDegrader,
    ComposedDeformation3D,
    GeometricWarp3D,
    MicroCrackInjector,
    SheetCompactionV2,
    SynthDeformConfig,
    apply_ct_degradation,
    apply_v2_ct_appearance,
    apply_v2_synth_deform,
    apply_v2_synth_deform_hard,
    apply_v2_synth_deform_mild,
    estimate_sheet_normal_zyx,
    frame_for,
    sample_v2_deform_recipe,
)

__all__ = [
    "CTAppearanceDegrader",
    "ComposedDeformation3D",
    "GeometricWarp3D",
    "MicroCrackInjector",
    "SheetCompactionV2",
    "SynthDeformConfig",
    "apply_ct_degradation",
    "apply_v2_ct_appearance",
    "apply_v2_synth_deform",
    "apply_v2_synth_deform_hard",
    "apply_v2_synth_deform_mild",
    "estimate_sheet_normal_zyx",
    "frame_for",
    "sample_v2_deform_recipe",
]
