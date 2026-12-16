"""The engine's set_shift on every Forge Neo calling convention: set_shift(shift, width, height), whose return value
goes in the infotext as Shift / Hires Shift, an older one's call by keyword, whose return value it ignores, and since
2026-12-13 set_shift(shift), the size coming from pass_size.py. FIBO 2 sets the shift (and the RoPE scale) from the size and leaves use_shift off, so it returns None and
the infotext has no Shift on either."""

import importlib
import types

import pytest
import torch

from forge_fibo2.native import rope
from forge_fibo2.native.shift import dynamic_shift
from tests.forge_stubs import installed, module, text_processing


class NewBase:
    """A newer Forge Neo's ForgeDiffusionEngine: set_shift(shift, width, height) returns the shift applied."""

    def set_shift(self, shift, width, height):
        raise AssertionError("FIBO 2 sets its shift itself")


class Predictor:
    def set_parameters(self, shift):
        self.shift = shift


def stubs():
    result = text_processing()
    logger = types.SimpleNamespace(debug=lambda message: None)
    memory_management = module("backend.memory_management", logger=logger)
    result["backend"].attention = module("backend.attention")
    result["backend"].memory_management = memory_management
    result.update({
        "backend.memory_management": memory_management,
        "backend.diffusion_engine": module("backend.diffusion_engine"),
        "backend.diffusion_engine.base": module("backend.diffusion_engine.base", ForgeDiffusionEngine=NewBase,
                                                ForgeObjects=object),
        "backend.patcher": module("backend.patcher"),
        "backend.patcher.clip": module("backend.patcher.clip", CLIP=object),
        "backend.patcher.unet": module("backend.patcher.unet", UnetPatcher=object),
        "backend.patcher.vae": module("backend.patcher.vae", VAE=object),
    })
    latent = module("huggingface_guess.latent", Flux2=object)
    model_list = module("huggingface_guess.model_list", BASE=object, ModelType=types.SimpleNamespace(FLOW="FLOW"))
    result.update({"huggingface_guess": module("huggingface_guess", latent=latent, model_list=model_list),
                   "huggingface_guess.latent": latent, "huggingface_guess.model_list": model_list})
    return result


@pytest.fixture
def engine():
    with installed(stubs()):
        engine_module = importlib.import_module("forge_fibo2.native.engine")
        result = engine_module.Fibo2Engine.__new__(engine_module.Fibo2Engine)
        result.use_shift = False  # as ForgeDiffusionEngine.__init__ leaves it
        model = types.SimpleNamespace(predictor=Predictor(), diffusion_model=types.SimpleNamespace())
        result.forge_objects = types.SimpleNamespace(unet=types.SimpleNamespace(model=model))
        yield result


def applied(engine):
    model = engine.forge_objects.unet.model
    return model.predictor.shift, model.diffusion_model.rope_scale


def test_positional_size_sets_the_shift_and_returns_none(engine):
    # a newer Forge Neo's convention: no Shift in the infotext, as before
    assert engine.set_shift(3.0, 1424, 800) is None
    assert applied(engine) == (pytest.approx(dynamic_shift(1424, 800)), rope.auto_scale(1424, 800))
    # the slider's value plays no part
    engine.set_shift(9.0, 2048, 2048)
    assert applied(engine) == (pytest.approx(dynamic_shift(2048, 2048)), rope.auto_scale(2048, 2048))


def test_keyword_size_as_processing_calls_it(engine):
    # both Forge Neos' processing.py call it by keyword
    assert engine.set_shift(shift=3.0, width=1024, height=1024) is None
    assert applied(engine) == (pytest.approx(1.15), rope.auto_scale(1024, 1024))
    assert engine.fibo2_rope_scale == rope.auto_scale(1024, 1024)


def test_without_size_takes_1024(engine):
    assert engine.set_shift(3.0) is None
    assert applied(engine)[0] == pytest.approx(1.15)


def test_returns_the_shift_applied_with_use_shift(engine):
    # Forge's contract, should the engine ever show a Shift: the value it sampled with
    engine.use_shift = True
    assert engine.set_shift(3.0, 1424, 800) == pytest.approx(dynamic_shift(1424, 800))
    assert engine.set_shift(shift=3.0, width=1424, height=800) == applied(engine)[0]


def test_the_key_of_an_edit_follows_the_pictures_the_dit_reads(engine, monkeypatch):
    # edit_noise.py: the pictures as the conditioning made them, for as long as their reference latents stay
    engine_module = importlib.import_module("forge_fibo2.native.engine")
    monkeypatch.setattr(engine_module.memory_management, "load_model_gpu", lambda patcher: None, raising=False)
    monkeypatch.setattr(engine_module.settings, "references_enabled", lambda: True)
    engine.forge_objects.clip = types.SimpleNamespace(patcher=None)
    engine.text_engine_fibo2 = lambda prompt, images=None: "conds"
    engine.encode_reference = lambda image: image
    engine.fibo2_output_size, engine.fibo2_fill, engine.fibo2_pictures_key = (64, 48), False, 0
    engine.ref_latents, prompt = [], types.SimpleNamespace(is_negative_prompt=False)
    picture = torch.rand(1, 48, 64, 3)

    engine.ini_latent = None
    engine.get_learned_conditioning(prompt)
    assert engine.edit_key() == 0  # text to image
    engine.ini_latent = picture
    engine.get_learned_conditioning(prompt)
    key = engine.edit_key()
    assert key == engine_module.edit_noise.pictures_key([picture]) != 0
    engine.get_learned_conditioning(types.SimpleNamespace(is_negative_prompt=True))
    assert engine.edit_key() == key
    engine_module.dynamic_args.ref_latents.clear()  # Forge, at a model load
    assert engine.edit_key() == 0
    engine.ini_latent = picture
    engine.get_learned_conditioning(prompt)
    engine.get_learned_conditioning(prompt)  # the next picture, from text alone
    assert engine.edit_key() == 0
