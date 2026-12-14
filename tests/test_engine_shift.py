"""The engine's set_shift on both Forge Neo calling conventions: a newer Forge Neo's set_shift(shift, width, height),
whose return value goes in the infotext as Shift / Hires Shift, and an older one's call by keyword, whose return value
it ignores. FIBO 2 sets the shift (and the RoPE scale) from the size and leaves use_shift off, so it returns None and
the infotext has no Shift on either."""

import importlib
import types

import pytest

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


def test_set_size_before_the_pass(engine):
    # a Forge Neo since 2026-12-13 calls set_shift(shift) without the size; the script hands it over just after
    engine.set_shift(3.0)
    engine.set_size(1424, 800)
    assert applied(engine) == (pytest.approx(dynamic_shift(1424, 800)), rope.auto_scale(1424, 800))
    # the next pass (Hires fix) starts from the last size until the script gives its own
    engine.set_shift(3.0)
    assert applied(engine)[0] == pytest.approx(dynamic_shift(1424, 800))
    engine.set_size(2848, 1600)
    assert applied(engine) == (pytest.approx(dynamic_shift(2848, 1600)), rope.auto_scale(2848, 1600))


def test_set_size_twice_in_a_pass_announces_once(engine, capsys):
    engine.set_shift(3.0)
    engine.set_size(2048, 2048)
    engine.set_size(2048, 2048)
    assert capsys.readouterr().out.count("RoPE scale") == (rope.auto_scale(2048, 2048) != 1.0)


def test_pass_size():
    from forge_fibo2.native.shift import pass_size

    job = types.SimpleNamespace(width=1024, height=768, is_hr_pass=False, hr_upscale_to_x=2048, hr_upscale_to_y=1536)
    assert pass_size(job) == (1024, 768)
    job.is_hr_pass = True
    assert pass_size(job) == (2048, 1536)
    latent = types.SimpleNamespace(ndim=4, shape=(1, 16, 48, 64))
    assert pass_size(types.SimpleNamespace(), latent) == (1024, 768)
    assert pass_size(types.SimpleNamespace()) is None
