"""An edit's reference latents in Forge's memory estimate (native/memory.py)."""

import math

import torch

from forge_fibo2.native import memory


def area_estimate(input_shape):
    # Forge's KModel.memory_required: linear in batch * latent area
    return input_shape[0] * math.prod(input_shape[2:]) * 1000


def test_references_add_their_area_at_the_pass_batch():
    refs = [torch.zeros(1, 128, 64, 64), torch.zeros(1, 128, 32, 48)]
    estimate = memory.with_references(area_estimate, lambda: refs)
    shape = [2, 128, 64, 64]
    assert estimate(shape) == area_estimate(shape) + area_estimate([2, 128, 64, 64]) + area_estimate([2, 128, 32, 48])


def test_no_references_keeps_forges_estimate():
    refs = []
    estimate = memory.with_references(area_estimate, lambda: refs)
    assert estimate([1, 128, 64, 64]) == area_estimate([1, 128, 64, 64])
    # read when Forge asks: a text-to-image pass after an edit reserves nothing for the old references
    refs.append(torch.zeros(1, 128, 64, 64))
    assert estimate([1, 128, 64, 64]) == 2 * area_estimate([1, 128, 64, 64])
    refs.clear()
    assert estimate([1, 128, 64, 64]) == area_estimate([1, 128, 64, 64])


def test_scale_applies_to_the_whole_estimate():
    refs = [torch.zeros(1, 128, 64, 64)]
    estimate = memory.with_references(area_estimate, lambda: refs, lambda: 2.0)
    assert estimate([1, 128, 64, 64]) == 2 * 2 * area_estimate([1, 128, 64, 64])


def test_element_scale_only_for_quantized_checkpoints():
    # Forge counts "Mixed" ops at 1 byte; ComfyUI at the inference dtype's size
    assert memory.element_scale("MixedPrecisionOps", False, 2) == 2.0
    assert memory.element_scale("MixedPrecisionOps", False, 4) == 4.0
    # basic attention (Forge: 8 bytes) and plain checkpoints keep Forge's own size
    assert memory.element_scale("MixedPrecisionOps", True, 2) == 1.0
    assert memory.element_scale("ForgeOperations", False, 2) == 1.0
    assert memory.element_scale(None, False, 2) == 1.0


def test_wrapping_twice_does_not_count_twice():
    refs = [torch.zeros(1, 128, 64, 64)]
    once = memory.with_references(area_estimate, lambda: refs)
    assert memory.with_references(once, lambda: refs) is once
