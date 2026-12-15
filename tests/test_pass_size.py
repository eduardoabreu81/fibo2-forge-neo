"""The size of each sampling pass reaches the engine, whether Forge Neo passes it to set_shift (until 2026-12-13) or
not (since), and without any script running: the stand-ins below call set_shift where modules/processing.py does."""

import types

import pytest

from forge_fibo2.native import pass_size, rope
from forge_fibo2.native.shift import dynamic_shift
from tests.test_engine_shift import applied, engine  # noqa: F401


def expected(width, height):
    return pytest.approx(dynamic_shift(width, height)), rope.auto_scale(width, height)


def processing(passes_size):
    """Forge's modules.processing, as far as set_shift goes; passes_size: as until 2026-12-13."""

    class Processing:
        def __init__(self, sd_model, **values):
            self.sd_model, self.passes = sd_model, []
            self.__dict__.update(values)

        def shifted(self, width, height):
            self.sd_model.set_shift(shift=3.0, **(dict(width=width, height=height) if passes_size else {}))
            self.passes.append(applied(self.sd_model))

    class Txt2Img(Processing):
        enable_hr = False

        def sample(self):
            self.shifted(self.width, self.height)
            return self.sample_hr_pass() if self.enable_hr else "first"

        def sample_hr_pass(self):
            self.shifted(self.hr_upscale_to_x, self.hr_upscale_to_y)
            return "hires"

    class Img2Img(Processing):
        def sample(self):
            self.shifted(self.width, self.height)
            return "img2img"

    result = types.SimpleNamespace(StableDiffusionProcessingTxt2Img=Txt2Img, StableDiffusionProcessingImg2Img=Img2Img)
    pass_size.hook(result)
    return result


@pytest.mark.parametrize("passes_size", [False, True])
def test_every_pass_gets_its_own_size(engine, passes_size):  # noqa: F811
    engine.is_fibo2 = True
    forge = processing(passes_size)
    job = forge.StableDiffusionProcessingTxt2Img(engine, width=1024, height=768, enable_hr=True,
                                                 hr_upscale_to_x=2048, hr_upscale_to_y=1536)
    # a nested generation without scripts (Visage's refine, ADetailer) between two batches of the same job
    nested = forge.StableDiffusionProcessingImg2Img(engine, width=1024, height=1024)
    assert (job.sample(), nested.sample(), job.sample()) == ("hires", "img2img", "hires")
    assert job.passes == [expected(1024, 768), expected(2048, 1536)] * 2
    assert nested.passes == [expected(1024, 1024)]


def test_a_size_is_used_once(engine):  # noqa: F811
    # also when Forge passes the size itself: nothing is left for a later call without one
    for size in ({}, dict(width=1424, height=800)):
        engine.fibo2_pass_size = (2048, 2048)
        engine.set_shift(3.0, **size)
        engine.set_shift(3.0)
        assert applied(engine) == expected(1024, 1024)


def test_other_models_are_left_alone():
    calls = []
    other = types.SimpleNamespace(set_shift=lambda **kwargs: calls.append(kwargs), forge_objects=None)
    forge = processing(False)
    job = forge.StableDiffusionProcessingImg2Img(other, width=2048, height=2048)
    job.shifted = lambda width, height: other.set_shift(shift=3.0)
    assert job.sample() == "img2img"
    assert calls == [{"shift": 3.0}] and not hasattr(other, "fibo2_pass_size")
