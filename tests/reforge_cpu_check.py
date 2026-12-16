"""reForge CPU check of FIBO 2's editing recipe, masked edits, shape change, text pictures from the middle of the
generation and caption repair (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import json
import os
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
from modules_forge import family_hints, family_ui, families, native_pipeline  # noqa: E402

from forge_fibo2 import reforge  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def family_now():
    return families.describe(comfy.supported_models.Fibo2({"image_model": "fibo2"}))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: no reference field for FIBO 2", not family_ui.takes_references(family_now()))
import comfy.k_diffusion.sampling  # noqa: E402
import comfy.sample  # noqa: E402

from forge_fibo2.native import edit_noise  # noqa: E402

LATENT = torch.zeros(1, 128, 48, 64)
PLAIN_NOISE = comfy.sample.prepare_noise(LATENT, 42)
PLAIN_DRAW = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
reforge.apply()
later = comfy.sample.prepare_noise
comfy.sample.prepare_noise = lambda *a, **k: later(*a, **k)  # another extension, before the UI reloads
reforge.apply()


def noise_of(key):
    """Whether reForge's noise is the seed's own, shuffled once by key: the starting one and an ancestral sampler's."""
    draw = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
    return torch.equal(comfy.sample.prepare_noise(LATENT, 42), edit_noise.shuffle(PLAIN_NOISE, key)) and torch.equal(draw, edit_noise.shuffle(PLAIN_DRAW, key))


check("noise: the seed's own without an edit", noise_of(0))
family = family_now()
check("recipe registered once, on by default", (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()).count(reforge.RECIPE) == 1 and reforge.RECIPE in family.defaults.get("recipes", {}))
check("reForge shows its Reference images field for it", family_ui.takes_references(family))
p = types.SimpleNamespace(variant_recipes=None, variant_recipe=None, recipes=None)
active = native_pipeline.active(p, family, "encode")
check("the native path runs the recipe", active and active[0][1] is reforge.text_encode_fibo2_edit, str(active))

# the real ComfyUI FIBO 2 tokenizer behind a text encoder that only records what it would encode
from comfy.text_encoders.fibo2 import Fibo2Tokenizer, NULL_CAPTION  # noqa: E402

tok = Fibo2Tokenizer()


class RecordingClip:
    """ComfyUI's CLIP as reForge calls it, with the real FIBO 2 tokenizer; encoding gives a tensor filled with the
    number of pictures the tokens carry, so a test can tell the entries apart."""

    def __init__(self):
        self.calls = []

    def tokenize(self, text, **kw):
        self.text, self.kw = text, kw
        out = tok.tokenize_with_weights(text, **kw)
        self.tokens = [t for batch in out["qwen3vl_4b"] for t in batch]
        self.calls.append((text, kw, self.images_in()))
        return out

    def encode_from_tokens_scheduled(self, tokens):
        images = sum(1 for batch in tokens["qwen3vl_4b"] for t, *_ in batch if isinstance(t, dict) and t.get("type") == "image")
        return [[torch.full((1, 4, 8), float(images)), {"pooled_output": None}]]

    def images_in(self):
        return sum(1 for t, *_ in self.tokens if isinstance(t, dict) and t.get("type") == "image")

    def decoded(self):
        ids = [t for t, *_ in self.tokens if isinstance(t, int)]
        return tok.qwen3vl_4b.tokenizer.decode(ids)


class FakeVae:
    def __init__(self):
        self.shapes, self.pictures = [], []

    def encode(self, x):
        self.shapes.append(tuple(x.shape))
        self.pictures.append(x.clone())
        return torch.zeros(1, 128, x.shape[1] // 16, x.shape[2] // 16)


reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=False))
clip, vae = RecordingClip(), FakeVae()
photo = torch.rand(1, 900, 1200, 3)
cond = reforge.text_encode_fibo2_edit(clip, "Add a red scarf around the neck of the fox", vae=vae, image1=photo)
check("edit: the picture goes to Qwen3-VL", clip.images_in() == 1, f"{clip.images_in()} image tokens")
check("edit: one picture fitted to the result's size", vae.shapes == [(1, 768, 1024, 3)], str(vae.shapes))
check("edit: reference latent on the conditioning", len(cond[0][1].get("reference_latents", [])) == 1)
text = clip.decoded()
check("edit: the edit JSON carries the instruction", '"edit_instruction"' in text and "red scarf" in text, text[:160])

check("edit: its noise shuffled once by its picture, after a UI reload too", reforge._generation["edit_key"] == edit_noise.pictures_key([vae.pictures[0]]) != 0 and noise_of(reforge._generation["edit_key"]))
reforge.text_encode_fibo2_edit(clip, "", vae=vae, image1=photo)
check("edit: the negative prompt leaves it as it is", noise_of(edit_noise.pictures_key([vae.pictures[0]])))
reforge.start()
check("the next generation has the seed's own noise again", noise_of(0))

vae.shapes.clear()
reforge.text_encode_fibo2_edit(clip, "Put <image_1> in <image_2>", vae=vae, image1=photo, image2=torch.rand(1, 1000, 1000, 3))
check("edit: two pictures, each at its trained size", len(vae.shapes) == 2 and clip.images_in() == 2, str(vae.shapes))

cond = reforge.text_encode_fibo2_edit(clip, "", vae=vae, image1=photo)
check("empty prompt (the negative): the null caption without pictures", clip.images_in() == 0 and "reference_latents" not in cond[0][1])

stripped = '"short_description": "a red apple on a table", "objects": ["description": "apple", "location": "center"]'
whole = reforge.repair_prompts(types.SimpleNamespace(prompts=[stripped], hr_prompts=None)) or None
batch = types.SimpleNamespace(prompts=[stripped, "plain words"], hr_prompts=[stripped])
reforge.repair_prompts(batch)
try:
    parsed = json.loads(batch.prompts[0])
except ValueError:
    parsed = None
check("caption braces put back after sd-dynamic-prompts", isinstance(parsed, dict) and parsed.get("short_description") == "a red apple on a table", batch.prompts[0])
check("plain prompts unchanged, hires prompts repaired too", batch.prompts[1] == "plain words" and batch.hr_prompts[0] == batch.prompts[0])

reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=True, hr_upscale_to_x=1536, hr_upscale_to_y=1152))
check("hires pass: the hires size", reforge.pass_size() == (1536, 1152))
reforge.set_generation(None)
# --- the three Forge Neo features, on reForge ----------------------------------------------------------------------
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import comfy.text_encoders.fibo2 as te  # noqa: E402
from modules import images as webui_images  # noqa: E402
from modules_forge import prompt_route  # noqa: E402

from forge_fibo2.native import caption, masking, phases  # noqa: E402

GREY = 128 / 255
check("reForge functions wrapped once (apply ran twice)",
      all(reforge.is_wrapped(f) and not reforge.is_wrapped(f.__wrapped__) for f in (native_pipeline.references, native_pipeline.init_latent, te.draw_text_image)))
check("missing_extras() finds nothing missing", not reforge.missing_extras(), "; ".join(reforge.missing_extras()))


def as_pil(tensor):
    return Image.fromarray(np.clip(np.round(tensor[0].numpy() * 255.0), 0, 255).astype(np.uint8))


def pixels_of(image):
    # an img2img picture as reForge hands it to init_latent: (1, 3, H, W) in [0, 1]
    return torch.from_numpy(np.moveaxis(np.array(image.convert("RGB")).astype(np.float32) / 255.0, 2, 0))[None]


def img2img_p(family, init, width, height, resize_mode=0, references=None):
    vae = FakeVae()
    sd_model = types.SimpleNamespace(family=family, forge_objects=types.SimpleNamespace(vae=vae))
    return types.SimpleNamespace(sd_model=sd_model, init_images=[init], width=width, height=height, resize_mode=resize_mode,
                                 inpainting_fill=1, reference_images=references, variant_recipes=None, variant_recipe=None,
                                 recipes=None, mask_for_overlay=None, is_hr_pass=False, extra_generation_params={}), vae


def run_img2img(p, family, pp, pixels, prompt):
    """What reForge does for the request: the script's hooks, init_latent (wrapped), then the prompt's encoder."""
    reforge.start()
    reforge.prepare_init(p, pp)
    native_pipeline.init_latent(p, pixels, pp.get("image_mask"))
    vae = p.sd_model.forge_objects.vae
    vae.shapes.clear()  # reForge's own encode of the init latent; only the edit's pictures are checked
    vae.pictures.clear()
    reforge.set_generation(p)
    clip = RecordingClip()
    encoder = native_pipeline.references(p, family)
    cond = encoder(clip, "literal", prompt) if encoder is not None else None
    return clip, cond


# masked edit: img2img Inpaint, the init picture becomes the picture to edit, its painted area greyed out
init = as_pil(torch.rand(1, 768, 1024, 3))
mask = np.zeros((768, 1024), dtype=np.uint8)
mask[200:400, 300:600] = 255
mask[500, 100] = 127  # under the threshold: kept
mask = Image.fromarray(mask)
p, vae = img2img_p(family, init, 1024, 768)
pixels = pixels_of(init)
clip, cond = run_img2img(p, family, {"crop_region": None, "image_mask": mask}, pixels, "Change the coat to a red wool coat")
edited = vae.pictures[0] if vae.pictures else None
region = torch.from_numpy(np.array(mask) >= 128)
check("masked edit: the init picture goes to Qwen3-VL and the VAE", clip.images_in() == 1 and vae.shapes == [(1, 768, 1024, 3)], f"{clip.images_in()} images, {vae.shapes}")
check("masked edit: the painted area is grey", edited is not None and bool((edited[0][region] == GREY).all()))
original = pixels[0].movedim(0, -1)
check("masked edit: the rest of the picture is unchanged", edited is not None and torch.equal(edited[0][~region], original[~region]))
check("masked edit: the edit JSON carries the instruction", '"edit_instruction"' in clip.decoded() and "red wool coat" in clip.decoded())
check("masked edit: reference latent on the conditioning", cond is not None and len(cond[0][1].get("reference_latents", [])) == 1)
check("masked edit: its noise shuffled by the greyed picture", noise_of(edit_noise.pictures_key([edited])) and reforge._generation["edit_key"] != 0)
reforge.finish(p)
check("masked edit: the noise as it was afterwards", noise_of(0))
check("masked edit: the request's Reference images are put back afterwards", p.reference_images is None and reforge._edit["mask"] is None)

# with a Reference image as well: the init picture first, both pictures, nothing greyed (upstream greys one picture only)
other = as_pil(torch.rand(1, 1000, 1000, 3))
p, vae = img2img_p(family, init, 1024, 768, references=[other])
clip, cond = run_img2img(p, family, {"crop_region": None, "image_mask": mask}, pixels, "Put the hat of <image_2> on her")
expected = caption.edit_images([original[None], pixels_of(other)[0].movedim(0, -1)[None]])  # each at its trained size
check("masked edit + a Reference image: two pictures, the init one first, not greyed",
      clip.images_in() == 2 and len(vae.pictures) == 2 and all(torch.equal(a, b) for a, b in zip(vae.pictures, expected)), str(vae.shapes))
reforge.finish(p)
check("... and the Reference images list is the request's again", p.reference_images == [other])

# no mask, same proportions: img2img stays plain image-to-image, nothing is added
p, vae = img2img_p(family, init, 1024, 768)
clip, cond = run_img2img(p, family, {"crop_region": None, "image_mask": None}, pixels, "a red coat")
check("no mask: plain image-to-image keeps the seed's own noise", noise_of(0))
check("no mask: img2img stays plain (no picture added, no greying)", p.reference_images is None and clip.images_in() == 0 and not vae.shapes)
reforge.finish(p)

# only on reForge's Fibo2 path: another family's img2img is left as it is
other_family = types.SimpleNamespace(name="Flux2", recipes=(), defaults={})
p, vae = img2img_p(other_family, init, 1024, 768)
reforge.start()
reforge._edit["capture"] = True  # even if a masked edit were pending
native_pipeline.init_latent(p, pixels, mask)
check("another family: the init picture is not taken", p.reference_images is None)
check("another family: no encoder added for text alone", native_pipeline.references(p, other_family) is None)
reforge.start()

# shape change, txt2img: one reference picture of other proportions, fitted inside the result, the sides grey
reforge.start()
reforge.set_generation(types.SimpleNamespace(width=1424, height=800, is_hr_pass=False))
clip, vae = RecordingClip(), FakeVae()
portrait = torch.rand(1, 1024, 768, 3)
reforge.text_encode_fibo2_edit(clip, "Extend the scene into the grey areas on both sides", vae=vae, image1=portrait)
left, top, right, bottom = caption.fill_box((768, 1024), (1424, 800))
inner = (left + masking.OVERLAP, right - masking.OVERLAP)
out = vae.pictures[0][0] if vae.pictures else None
padded = caption.pad(portrait, 1424, 800)[0]
check("shape: its noise shuffled by the fitted picture", noise_of(edit_noise.pictures_key([vae.pictures[0]])))
check("shape: the result's size", vae.shapes == [(1, 800, 1424, 3)], str(vae.shapes))
check("shape: the picture fitted inside, between the sides", (left, right) == (412, 1012))
check("shape: the sides and the overlap are grey", out is not None and bool((out[:, :inner[0]] == GREY).all() and (out[:, inner[1]:] == GREY).all()))
check("shape: the picture is kept inside", out is not None and torch.equal(out[:, inner[0]:inner[1]], padded[:, inner[0]:inner[1]]))

# same proportions: cropped to the size as before, nothing grey
clip, vae = RecordingClip(), FakeVae()
reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=False))
same = torch.rand(1, 900, 1200, 3)
reforge.text_encode_fibo2_edit(clip, "Add a scarf", vae=vae, image1=same)
check("same proportions: the picture as before (fitted, not padded, not greyed)", torch.equal(vae.pictures[0], caption.fit(same, 1024, 768)))

# hires pass: the sides at the hires size
clip, vae = RecordingClip(), FakeVae()
reforge.set_generation(types.SimpleNamespace(width=1424, height=800, is_hr_pass=True, hr_upscale_to_x=2136, hr_upscale_to_y=1200))
reforge.text_encode_fibo2_edit(clip, "Extend the scene", vae=vae, image1=portrait)
box = caption.fill_box((768, 1024), (2128, 1200))
check("shape, hires pass: the hires size, its sides grey", vae.shapes == [(1, 1200, 2128, 3)] and bool((vae.pictures[0][0][:, :box[0]] == GREY).all()), str(vae.shapes))
reforge.set_generation(None)

# shape change, img2img "Resize and fill": the sides it stretches are greyed and redrawn
portrait_pil = as_pil(portrait)
p, vae = img2img_p(family, portrait_pil, 1424, 800, resize_mode=2)
filled = webui_images.resize_image(2, portrait_pil, 1424, 800)  # what reForge makes of the init picture
clip, cond = run_img2img(p, family, {"crop_region": None, "image_mask": None}, pixels_of(filled), "Extend the scene")
out = vae.pictures[0][0] if vae.pictures else None
filled_t = pixels_of(filled)[0].movedim(0, -1)
check("Resize and fill: the init picture is the picture to edit", clip.images_in() == 1 and vae.shapes == [(1, 800, 1424, 3)], str(vae.shapes))
check("Resize and fill: the stretched sides are grey, the picture kept",
      out is not None and bool((out[:, :inner[0]] == GREY).all() and (out[:, inner[1]:] == GREY).all()) and torch.equal(out[:, inner[0]:inner[1]], filled_t[:, inner[0]:inner[1]]))
reforge.finish(p)

# Resize and fill with a painted mask: the sides join the mask (latent mask and overlay too)
painted = Image.new("L", (1424, 800), 0)
painted.paste(255, (600, 300, 800, 500))
p, vae = img2img_p(family, portrait_pil, 1424, 800, resize_mode=2)
p.mask_for_overlay = painted.copy()
reforge.start()
reforge.prepare_init(p, {"crop_region": None, "image_mask": painted})
joined = np.array(painted)
check("Resize and fill + Inpaint: the sides join the painted mask, in place",
      (joined[:, :inner[0]] == 255).all() and (joined[:, inner[1]:] == 255).all() and (joined[300:500, 600:800] == 255).all() and (joined[100, 700] == 0))
overlay = np.array(p.mask_for_overlay)
check("... and the overlay, so the stretched edges are not pasted back", (overlay[:, :inner[0]] == 255).all() and overlay[100, 700] == 0)
reforge.start()

# "Only masked" crops the picture: no sides
p, vae = img2img_p(family, portrait_pil, 1424, 800, resize_mode=2)
check("Only masked: no sides", reforge.side_mask(p, (0, 0, 100, 100)) is None)
p, vae = img2img_p(family, init, 1024, 768, resize_mode=2)
check("Resize and fill, same proportions: no sides", reforge.side_mask(p, None) is None)

# text pictures from the middle of the generation
SIGN = '{"short_description": "a bakery sign", "text_render": [{"text": "OPEN 24H", "location": "center"}]}'
p = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=family), reference_images=None, variant_recipes=None, variant_recipe=None, recipes=None)
encoder = native_pipeline.references(p, family)
check("text alone: reForge encodes it through the recipe", encoder is not None)
clip = RecordingClip()
cond = encoder(clip, "literal", SIGN)
early = [e for e in cond if "timestep_end" in e[1]]
late = [e for e in cond if "timestep_start" in e[1]]
check("text_render: two entries", len(cond) == 2 and len(early) == 1 and len(late) == 1, str([sorted(e[1]) for e in cond]))
check("text_render: the text picture only in the late entry", early and late and float(early[0][0][0, 0, 0]) == 0 and float(late[0][0][0, 0, 0]) == 1)
check("text_render: the early entry has the marker left empty, as ComfyUI's text_images=False", [kw.get("text_images", True) for _, kw, _ in clip.calls] == [True, False])


def active_entries(conds, sigma):
    # comfy.samplers.get_area_and_mult's range test, with a float32 sigma as the sampler has it
    t = torch.tensor([sigma], dtype=torch.float32)
    return [k for k, (_, extra) in enumerate(conds) if not ("timestep_start" in extra and t[0] > extra["timestep_start"] or "timestep_end" in extra and t[0] < extra["timestep_end"])]


sigmas = [1.0, 0.95, 0.9001, phases.TEXT_IMAGES_SIGMA + phases.TOLERANCE, 0.9000005, 0.9, 0.8999999, 0.5, 0.0]
sigmas += [float(np.nextafter(np.float32(reforge.LATE_START), np.float32(np.inf))), reforge.LATE_START]
late_index = next((k for k, e in enumerate(cond) if e is late[0]), -1) if late else -1
rows = [(s, active_entries(cond, s), phases.is_late(float(np.float32(s)))) for s in sigmas]
check("text_render: exactly one entry per step, the late one where Forge Neo's phases.is_late holds",
      all(len(a) == 1 and (a[0] == late_index) == is_late for _, a, is_late in rows), str(rows))

# reForge's native path keeps the two entries: the prompt's schedule, the flat list the sampler gets, the negative too
check("Fibo2's text route is literal (no prompt editing to move the ranges)", prompt_route.probe(RecordingClip()) == "literal")
scheduled = prompt_route.encode_prompt(RecordingClip(), "literal", SIGN, 20, False, encoder)
negative = prompt_route.encode_schedule(RecordingClip(), "literal", SIGN, 20, False, encoder)
for x in scheduled + [negative]:
    prompt_route.set_ranges(x, torch.linspace(1, 0, 21))
flat_pos, flat_neg = prompt_route.flat(scheduled), prompt_route.flat([negative])
check("native path: positive and negative keep both entries and their ranges",
      all([e[1].get("timestep_end") for e in x] == [reforge.EARLY_END, None] and [e[1].get("timestep_start") for e in x] == [None, reforge.LATE_START] for x in (flat_pos, flat_neg)))

# the whole of reForge's conds(), first pass and hires pass
sd_model = types.SimpleNamespace(family=family_now(), forge_objects=types.SimpleNamespace(clip=RecordingClip(), vae=FakeVae()))
for hr in (False, True):
    p = types.SimpleNamespace(sd_model=sd_model, extra_generation_params={}, reference_images=None, variant_recipes=None, variant_recipe=None,
                              recipes=None, init_latent=None, batch_size=1, width=1024, height=1024, is_hr_pass=hr, hr_upscale_to_x=1536, hr_upscale_to_y=1536)
    pos, neg = native_pipeline.conds(p, sd_model.forge_objects.clip, SIGN, "", 20)
    pos, neg = prompt_route.flat(pos), prompt_route.flat([neg[0]])
    check(f"conds(){' hires' if hr else ''}: two positive entries, the late with the text picture; the negative one null caption",
          len(pos) == 2 and pos[1][1].get("timestep_start") == reforge.LATE_START and float(pos[1][0][0, 0, 0]) == 1 and len(neg) == 1 and not set(neg[0][1]) & {"timestep_start", "timestep_end"},
          f"{[sorted(e[1]) for e in pos]} / {[sorted(e[1]) for e in neg]}")

# nothing changes without text_render, and the edit keeps its text pictures all along (as Forge Neo)
clip = RecordingClip()
cond = encoder(clip, "literal", '{"short_description": "a red apple on a table"}')
check("no text_render: one entry, no range, one encode", len(cond) == 1 and not set(cond[0][1]) & {"timestep_start", "timestep_end"} and len(clip.calls) == 1)
cond = encoder(RecordingClip(), "literal", "a bakery at dawn")
check("plain prompt: one entry, no range", len(cond) == 1 and not set(cond[0][1]) & {"timestep_start", "timestep_end"})
reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=False))
clip = RecordingClip()
cond = reforge.text_encode_fibo2_edit(clip, json.dumps({"edit_instruction": "Write OPEN on the sign", "text_render": [{"text": "OPEN"}]}), vae=FakeVae(), image1=photo)
check("edit with text_render: one entry, the picture and the text picture together", len(cond) == 1 and clip.images_in() == 2 and "timestep_start" not in cond[0][1])
reforge.set_generation(None)

# text pictures drawn with Bria's fonts: the same picture for what the built-in font has, the fallback for accents
font = tok.font
ascii_ok = torch.equal(te.draw_text_image("OPEN 24H", font), te.draw_text_image.__wrapped__("OPEN 24H", font))
accented = te.draw_text_image("CAFÉ COM LEITE", font)
check("text pictures: ASCII text drawn as ComfyUI draws it", ascii_ok)
check("text pictures: accented text with Bria's fallback fonts", torch.equal(accented, caption.text_picture("CAFÉ COM LEITE")) and not torch.equal(accented, te.draw_text_image.__wrapped__("CAFÉ COM LEITE", font)))
print("info: Fibo2 size multiple", getattr(family, "size_multiple", None), "/ mu by resolution:", __import__("modules_forge.family_controls", fromlist=["x"]).mu_default(family, None))
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
