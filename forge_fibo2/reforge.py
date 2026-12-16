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
#
# The rest of what Forge Neo's engine does, on reForge too, through the same pure functions (native/masking.py,
# native/caption.py, native/text_images.py):
# - Masked edits: img2img Inpaint, as on Forge Neo. reForge only runs a recipe on the pictures of its Reference images
#   field, so when img2img has an area to redraw (a painted mask, or the sides "Resize and fill" adds) the init
#   picture, as reForge prepared it for its latent, goes first among the reference pictures; with a single picture
#   the area is greyed out for Qwen3-VL and the VAE, as Bria's pipeline does. Without such an area img2img stays
#   reForge's plain image-to-image, and the Reference images field edits as before.
# - Changing the shape: txt2img with one reference picture of other proportions than the size sliders fits it inside
#   the result and greys the sides for the model to draw (Bria's outpainting template); img2img "Resize and fill"
#   masks the sides it fills.
# - Text pictures from the middle of the generation: with no picture to edit, a caption with text_render entries is
#   encoded twice, without and with the text pictures, and returned as two conditioning entries whose sigma ranges
#   split at phases.TEXT_IMAGES_SIGMA, Forge Neo's threshold (phases.is_late); the text pictures are drawn with Bria's
#   fonts (text_images.py), where ComfyUI has only Pillow's built-in one.
# - The noise of an edit, shuffled by its pictures (native/edit_noise.py), so the seed that made a picture can edit it.
# reForge has no hook for the last two parts of the img2img flow, so three of its functions are wrapped in memory:
# native_pipeline.references (the recipe also encodes text alone), native_pipeline.init_latent (it hands over the init
# picture) and comfy.text_encoders.fibo2.draw_text_image (FIBO 2's own text pictures). Each wrapper does exactly what
# reForge's function does unless the family is Fibo2. No reForge file is edited.

import sys
import types

import numpy as np
import torch

from .native import caption, edit_noise, masking, phases
from .native.vgl import restore_caption_json

TAG = "[FIBO 2]"
SCRIPT_TITLE = "FIBO 2"  # the title of the extension's script, as reForge lists it
FAMILY = "Fibo2"
RECIPE = "fibo2_edit"
RECIPE_MODULE = "fibo2_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "text_encode_fibo2_edit"
WRAPPED = "_fibo2_wrapped"  # marks a reForge function this module wrapped, so a UI reload does not wrap it again

# the running generation, set by the script (the pass size is read from it when needed), and what its noise is shuffled
# by: the pictures of its edit, 0 without any
_generation = {"p": None, "edit_key": 0}
# the masked edit of the running generation: img2img's mask (painted area and filled sides), whether the init
# picture is still to be taken from reForge's init_latent, and the Reference images list it replaced, to put back
_edit = {"mask": None, "capture": False, "references": None, "injected": False, "told": False}


def _float32_at_most(value: float) -> np.float32:
    # the largest float32 not above value: a step's sigma is a float32 tensor, compared in float32
    out = np.float32(value)
    return np.nextafter(out, np.float32(-np.inf)) if float(out) > value else out


# The two sigma ranges of a caption with text_render entries, as ComfyUI's sampler reads them (comfy/samplers.py,
# get_area_and_mult: an entry is left out above its timestep_start and below its timestep_end): the entry with the
# text pictures exactly where Forge Neo's phases.is_late(sigma) holds, the one without them everywhere else
LATE_START = float(_float32_at_most(phases.TEXT_IMAGES_SIGMA + phases.TOLERANCE))
EARLY_END = float(np.nextafter(np.float32(LATE_START), np.float32(np.inf)))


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


def missing_extras() -> list[str]:
    """What reForge lacks for masked edits, the shape change and the text pictures from the middle of the generation:
    those stay off without it, editing with the Reference images field still works."""
    import inspect

    missing = []
    try:
        from modules_forge import native_pipeline

        for name in ("references", "init_latent", "active", "recipe", "call"):
            if not callable(getattr(native_pipeline, name, None)):
                missing.append(f"modules_forge.native_pipeline.{name}")
        import comfy.text_encoders.fibo2 as te

        if "text_images" not in inspect.signature(te.Fibo2Tokenizer.tokenize_with_weights).parameters:
            missing.append("the text_images argument of ComfyUI's FIBO 2 tokenizer")
        if not callable(getattr(te, "draw_text_image", None)):
            missing.append("comfy.text_encoders.fibo2.draw_text_image")
    except Exception as e:
        missing.append(f"{type(e).__name__}: {e}")
    return missing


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


# --- the recipe ---------------------------------------------------------------------------------------------------


def text_encode_fibo2_edit(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                           image6=None, image7=None, image8=None, image9=None, image10=None):
    """The fibo2_edit recipe: the prompt (an edit instruction, or a JSON caption with edit_instruction) with the
    pictures, and their latents for the DiT; a single picture with a masked area has it greyed out. An empty prompt
    stays the null caption, without the pictures; a prompt without pictures (reForge calls the recipe for text alone
    too, see wrap_references) gets the text pictures only from the middle of the generation."""
    import node_helpers

    pictures = [x for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    prompt = restore_caption_json(prompt)
    if not prompt.strip():
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    if not pictures:
        return text_phases(clip, prompt)
    width, height = pass_size()
    mask, fill = edit_mask(pictures, width, height)
    pictures = caption.edit_images(pictures, width, height, fill=fill)
    if mask is not None and len(pictures) == 1:
        # as upstream, of one picture only, its masked region greyed out for Qwen3-VL and the VAE
        pictures = [masking.grey_out(pictures[0], mask)]
    _generation["edit_key"] = edit_noise.pictures_key(pictures) if vae is not None else 0
    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=pictures))
    if vae is not None:
        with torch.inference_mode():
            latents = [vae.encode(x) for x in pictures]
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


def edit_mask(pictures, width, height) -> tuple:
    """(mask, fill) for the pictures of an edit: img2img's mask (prepare_init), or in txt2img the sides around a
    single picture whose proportions are other than the result's, which is then fitted inside the result on grey
    (fill) for the edit to draw them, as Forge Neo does with a single ImageStitch picture."""
    if _edit["mask"] is not None:
        return _edit["mask"], False
    p = _generation["p"]
    if len(pictures) != 1 or width is None or height is None or getattr(p, "init_images", None):
        return None, False
    picture = (pictures[0].shape[2], pictures[0].shape[1])
    size = (max(16, width // 16 * 16), max(16, height // 16 * 16))
    if caption.same_proportions(picture, size):
        return None, False
    if not _edit["told"]:
        _edit["told"] = True
        print(f"{TAG} the {picture[0]}x{picture[1]} reference picture is fitted inside {width}x{height} and the sides "
              f"are filled in; for the picture's own proportions, set the sliders to them")
    return masking.fill_mask(size, caption.fill_box(picture, size)), True


def text_phases(clip, prompt):
    """The conditioning of a prompt without pictures. A caption with text_render entries gives two entries: the
    caption without the text pictures while sigma is above Forge Neo's threshold (phases.is_late), with them from
    there on, as Bria's pipeline shows Qwen3-VL the text pictures only from the middle of the generation; ComfyUI's
    sampler keeps each entry to its range (timestep_start / timestep_end, in sigma, so the split does not move with
    the shift). Anything else encodes once, as reForge would."""
    late = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    if not caption.has_text_render(prompt):
        return late
    early = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, text_images=False))
    return ([[cond, dict(extra, timestep_end=EARLY_END)] for cond, extra in early]
            + [[cond, dict(extra, timestep_start=LATE_START)] for cond, extra in late])


# --- img2img: the init picture as the picture to edit ---------------------------------------------------------------


def start() -> None:
    """Every generation starts without a masked edit (img2img sets one up in prepare_init) and with its own noise."""
    _generation["edit_key"] = 0
    _edit.update(mask=None, capture=False, references=None, injected=False, told=False)


def recipe_on(p, family=None) -> bool:
    """Whether the generation runs the fibo2_edit recipe (on by default, the request can turn it off)."""
    from modules_forge import native_pipeline

    family = family if family is not None else p.sd_model.family
    return any(name == RECIPE for name, _, _ in native_pipeline.active(p, family, "encode"))


def side_mask(p, region):
    """The sides img2img's "Resize and fill" stretches the picture's edges out to, as a mask of the result's size
    (white where the edit draws), or None when the picture has the result's proportions, or "Only masked" crops it.
    caption.fill_box is where reForge's resize_image (mode 2) puts the picture."""
    if getattr(p, "resize_mode", 0) != 2 or region is not None:
        return None
    size = (p.width, p.height)
    box = caption.fill_box(p.init_images[0].size, size)
    return None if box == (0, 0, *size) else masking.fill_mask(size, box)


def join_sides(p, mask, sides):
    """The painted mask with the sides added, in place: it is reForge's latent mask too, so the sides are redrawn,
    and the overlay would paste the stretched edges back over the result. As Forge Neo's Fibo2MaskedEdit.fill_sides."""
    if mask is None:
        return sides
    from PIL import Image, ImageChops

    mask.paste(Image.new(mask.mode, mask.size, "white"), (0, 0), sides)
    if getattr(p, "mask_for_overlay", None) is not None:
        overlay = p.mask_for_overlay.convert("L")
        p.mask_for_overlay = ImageChops.lighter(overlay, sides.resize(overlay.size))
    return mask


def prepare_init(p, pp) -> None:
    """img2img with FIBO 2, before reForge prepares the init picture (before_process_init_images): with an area to
    redraw, the inpaint mask as reForge prepared it (inverted, cropped for "Only masked", resized) and the sides of
    "Resize and fill", the init picture is to become the picture to edit (use_init_picture)."""
    if not getattr(p, "init_images", None) or not recipe_on(p):
        return
    region, mask = pp.get("crop_region"), pp.get("image_mask")
    sides = side_mask(p, region)
    if sides is not None:
        mask = join_sides(p, mask, sides)
    if mask is not None:
        _edit.update(mask=mask.copy(), capture=True)


def use_init_picture(p, pixels) -> None:
    """The init picture as reForge prepared it for its latent (resized or cropped as img2img asks, the painted area
    filled as "Masked content" asks: the picture Forge Neo's engine edits), first among the Reference images, so
    reForge runs the recipe with it; the Reference images given stay after it, as <image_2>, <image_3>..."""
    from PIL import Image

    array = pixels[0, :3].movedim(0, -1).float().cpu().numpy()
    picture = Image.fromarray(np.clip(np.round(array * 255.0), 0, 255).astype(np.uint8))
    _edit.update(references=getattr(p, "reference_images", None), injected=True)
    p.reference_images = [picture, *(getattr(p, "reference_images", None) or [])]
    print(f"{TAG} img2img: the init picture is the picture to edit"
          + (", with the painted area greyed out" if len(p.reference_images) == 1 else
             f", with {len(p.reference_images) - 1} more reference picture(s) (the area is greyed out with one picture only)"))


def finish(p) -> None:
    """After the generation: the Reference images as the request gave them, and no masked edit left over."""
    if _edit["injected"] and p is not None:
        p.reference_images = _edit["references"]
    start()
    set_generation(None)


# --- wrappers of reForge functions, in memory ---------------------------------------------------------------------


def is_wrapped(function) -> bool:
    return getattr(function, WRAPPED, False)


def wrap_references(original):
    """native_pipeline.references: the encoder of a request with reference pictures, None without them, when reForge
    encodes the prompt as it is. For Fibo2 with the recipe on, the recipe encodes text alone too (text_phases)."""

    def references(p, family):
        encoder = original(p, family)
        if encoder is not None or getattr(family, "name", None) != FAMILY or not recipe_on(p, family):
            return encoder
        from modules_forge import native_pipeline, prompt_route

        function = native_pipeline.recipe(RECIPE)

        def text_encoder(clip, route, text):
            return native_pipeline.call(RECIPE, function, clip, prompt_route.text(route, text))
        return text_encoder

    setattr(references, WRAPPED, True)
    references.__wrapped__ = original
    return references


def wrap_init_latent(original):
    """native_pipeline.init_latent(p, pixels, mask): reForge's latent of the img2img picture. When a Fibo2 masked
    edit is set up (prepare_init), the same pixels become the picture to edit."""

    def init_latent(p, pixels, mask=None):
        latent = original(p, pixels, mask)
        if _edit["capture"] and is_fibo2(p):
            _edit["capture"] = False
            use_init_picture(p, pixels)
        return latent

    setattr(init_latent, WRAPPED, True)
    init_latent.__wrapped__ = original
    return init_latent


def wrap_draw_text_image(original):
    """comfy.text_encoders.fibo2.draw_text_image(text, font): ComfyUI draws a text_render text with Pillow's built-in
    font only, which lacks accented letters; the extension draws it as Bria's training did, with its fallback fonts
    (text_images.py), the same picture for text the built-in font has. Only FIBO 2's tokenizer calls it."""

    def draw_text_image(text, font):
        try:
            return caption.text_picture(text)
        except Exception:  # no FreeType Pillow, or the fonts are missing: ComfyUI's picture
            return original(text, font)

    setattr(draw_text_image, WRAPPED, True)
    draw_text_image.__wrapped__ = original
    return draw_text_image


def patch_pipeline() -> bool:
    """Wraps the three reForge functions (once, a UI reload imports the script again); False, and they stay as they
    are, when reForge lacks any of them."""
    missing = missing_extras()
    if missing:
        print(f"{TAG} reForge lacks what masked edits, changing the shape and the text pictures from the middle of the "
              f"generation need, so they stay off (editing with Reference images works): {'; '.join(missing)}")
        return False
    import comfy.text_encoders.fibo2 as te
    from modules_forge import native_pipeline

    if not is_wrapped(native_pipeline.references):
        native_pipeline.references = wrap_references(native_pipeline.references)
    if not is_wrapped(native_pipeline.init_latent):
        native_pipeline.init_latent = wrap_init_latent(native_pipeline.init_latent)
    if not is_wrapped(te.draw_text_image):
        te.draw_text_image = wrap_draw_text_image(te.draw_text_image)
    return True


# --- setup ----------------------------------------------------------------------------------------------------------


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
    extras = patch_pipeline()
    edit_noise.hook_comfy(lambda: _generation["edit_key"])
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
    print(f"{TAG} reForge: FIBO 2 edits with reference pictures (the Reference images field)"
          + (", masked edits and new shapes in img2img, text pictures from the middle of the generation" if extras else "")
          + ", and JSON captions survive sd-dynamic-prompts")


def is_fibo2(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def repair_prompts(p) -> None:
    """The JSON caption of every prompt of this batch, as sd-dynamic-prompts left it, made whole again (in place)."""
    for name in ("prompts", "hr_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = [restore_caption_json(x) if isinstance(x, str) else x for x in prompts]
