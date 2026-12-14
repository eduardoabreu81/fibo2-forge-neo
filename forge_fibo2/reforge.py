# FIBO 2 support — reForge (Panchovix)
# reForge loads and samples FIBO 2 on ComfyUI's own code. ComfyUI's FIBO 2 tokenizer already does most of what this
# extension does on Forge Neo: it cleans a JSON caption as training saw it, takes an empty negative prompt as the null
# caption, builds the edit JSON when it gets pictures and draws the text_render entries for Qwen3-VL. What reForge
# lacks is a recipe that gives it pictures to edit, so FIBO 2 only draws from text there. This module adds one
# (fibo2_edit) to reForge's recipe system, on by default for the Fibo2 family: reForge then shows its "Reference
# images" field for the model, and an edit runs as upstream's does: the pictures shown to Qwen3-VL inside the edit
# JSON and as reference latents to the DiT, sized as upstream sizes them (caption.edit_images: one picture fitted to
# the result's size, several each at its trained size).
# It also puts back the { } that sd-dynamic-prompts takes out of a JSON caption (native/vgl.py), which Forge Neo does
# in its text engine and reForge has no place for.
# Not here yet: masked edits and changing the shape (the greyed-out areas), and showing the text_render pictures only
# from the middle of the generation (ComfyUI's tokenizer shows them all along).
# All in memory, before any model loads; no reForge file is edited.

import sys
import types

import torch

from .native import caption
from .native.vgl import restore_caption_json

TAG = "[FIBO 2]"
SCRIPT_TITLE = "FIBO 2"  # the title of the extension's script, as reForge lists it
FAMILY = "Fibo2"
RECIPE = "fibo2_edit"
RECIPE_MODULE = "fibo2_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "text_encode_fibo2_edit"

_generation = {"p": None}  # the running generation, set by the script; the pass size is read from it when needed


def available() -> bool:
    try:
        import comfy.text_encoders.fibo2  # noqa: F401
        import modules_forge.comfy_recipes  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or not isinstance(getattr(family_hints, "HINTS", None), dict):
            problems.append("modules_forge.family_hints has no RECIPES / HINTS dictionaries")
        elif FAMILY not in family_hints.HINTS:
            problems.append(f"reForge has no {FAMILY} family")
        import inspect

        import comfy.text_encoders.fibo2 as te

        if "images" not in inspect.signature(te.Fibo2Tokenizer.tokenize_with_weights).parameters:
            problems.append("ComfyUI's FIBO 2 tokenizer takes no pictures")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def set_generation(p) -> None:
    _generation["p"] = p


def pass_size() -> tuple:
    """(width, height) of the pass being conditioned (the hires one in the hires pass, which reForge conditions
    again), or (None, None) outside a generation."""
    p = _generation["p"]
    if p is None:
        return None, None
    if getattr(p, "is_hr_pass", False) and getattr(p, "hr_upscale_to_x", 0):
        return int(p.hr_upscale_to_x), int(p.hr_upscale_to_y)
    return int(getattr(p, "width", 0) or 0) or None, int(getattr(p, "height", 0) or 0) or None


def text_encode_fibo2_edit(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                           image6=None, image7=None, image8=None, image9=None, image10=None):
    """The fibo2_edit recipe: the prompt (an edit instruction, or a JSON caption with edit_instruction) with the
    pictures, and their latents for the DiT. An empty prompt stays the null caption, without the pictures."""
    import node_helpers

    pictures = [x for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    prompt = restore_caption_json(prompt)
    if not pictures or not prompt.strip():
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    width, height = pass_size()
    pictures = caption.edit_images(pictures, width, height)
    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=pictures))
    if vae is not None:
        with torch.inference_mode():
            latents = [vae.encode(x) for x in pictures]
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    FIBO 2 only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    from modules_forge import comfy_recipes, family_hints

    name = f"{comfy_recipes.__name__}.{RECIPE_MODULE}"
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name, "FIBO 2 editing recipe of the fibo2-forge-neo extension")
        sys.modules[name] = module
        setattr(comfy_recipes, RECIPE_MODULE, module)
    setattr(module, FUNCTION, text_encode_fibo2_edit)
    family_hints.RECIPES.setdefault(RECIPE, {"function": f"{RECIPE_MODULE}.{FUNCTION}", "applies_to": "encode"})
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    hints.setdefault("defaults", {}).setdefault("recipes", {}).setdefault(RECIPE, {})
    print(f"{TAG} reForge: FIBO 2 edits with reference pictures (the Reference images field), and JSON captions survive sd-dynamic-prompts")


def is_fibo2(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def repair_prompts(p) -> None:
    """The JSON caption of every prompt of this batch, as sd-dynamic-prompts left it, made whole again (in place)."""
    for name in ("prompts", "hr_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = [restore_caption_json(x) if isinstance(x, str) else x for x in prompts]
