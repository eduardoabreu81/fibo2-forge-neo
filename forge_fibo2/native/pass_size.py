# FIBO 2 support for Forge Neo
# The size of the sampling pass about to run, for the engine's time shift and RoPE scale (engine.set_shift).
#
# Forge Neo passed it to set_shift until 2026-12-13 (8ab99171), and now passes the Shift slider's value only. Forge
# calls set_shift first thing in each pass, so the size is left on the engine as the pass starts. Not from a script's
# process_before_every_sampling: a nested generation may run without scripts or with a few of them (Visage's refine,
# ADetailer), and Forge's own scripts that read the shift there (Sparse Attention) run before the extension's.
#
# No Forge imports: the CPU tests run it as is.

import functools


def _hand_over(cls, name, size) -> None:
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        if getattr(self.sd_model, "is_fibo2", False):
            self.sd_model.fibo2_pass_size = size(self)
        return original(self, *args, **kwargs)

    setattr(cls, name, wrapper)


def hook(processing) -> None:
    """processing: Forge's modules.processing."""
    txt2img, img2img = processing.StableDiffusionProcessingTxt2Img, processing.StableDiffusionProcessingImg2Img
    for cls in (txt2img, img2img):
        _hand_over(cls, "sample", lambda p: (p.width, p.height))
    # Hires fix, which txt2img's sample starts once the first pass is done
    _hand_over(txt2img, "sample_hr_pass", lambda p: (p.hr_upscale_to_x, p.hr_upscale_to_y))
