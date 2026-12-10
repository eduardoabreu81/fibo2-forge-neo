# FIBO 2 support for Forge Neo
# Forge's memory estimate for a FIBO 2 sampling pass, brought to ComfyUI's. Forge sizes what it keeps free on the GPU
# from the latent alone and, for a quantized checkpoint ("Mixed" ops), at 1 byte an element
# (backend/modules/k_model.py, memory_required). ComfyUI adds the reference latents' shapes
# (model_base.Fibo2.memory_usage_factor_conds) and counts the inference dtype's size. FIBO 2 runs each reference as
# image tokens next to the picture's own, so a quantized edit got about a quarter of ComfyUI's estimate: a small
# checkpoint (W4A8, 4.9 GB) was loaded whole on an 8 GB card with no room left for the pass, and the driver spilled
# into system memory - on an RTX 2070 a 1024x1024 edit went from ~7 s a step to 40-49 s.
#
# The wrapper goes on the KModel, which every clone of the UNet patcher shares, and reads the references and the
# element size when Forge asks, so a text-to-image pass after an edit reserves nothing for the old references.


def with_references(estimate, references, scale=lambda: 1.0):
    """estimate(input_shape) -> bytes; references() -> the current reference latents, each (1, C, h, w), or None;
    scale() -> the factor Forge's element size is off by -> an estimate that adds each reference as one more latent
    of the same batch, as ComfyUI sums their areas, times scale()."""
    if getattr(estimate, "fibo2_references", False):
        return estimate

    def memory_required(input_shape):
        total = estimate(input_shape)
        for latent in references() or ():
            if latent is not None:
                total += estimate([input_shape[0], *latent.shape[1:]])
        return total * scale()

    memory_required.fibo2_references = True
    return memory_required


def element_scale(ops: str | None, basic_attention: bool, dtype_size: int) -> float:
    """The factor between ComfyUI's element size and Forge's: Forge counts a quantized checkpoint ("Mixed" ops) at 1
    byte, ComfyUI at the inference dtype's size; plain checkpoints and basic attention are left as Forge sizes them."""
    if basic_attention or not (ops or "").startswith("Mixed"):
        return 1.0
    return float(max(1, dtype_size))
