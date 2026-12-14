"""reForge CPU check of FIBO 2's editing recipe and caption repair (no weights, no GPU).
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
reforge.apply()
reforge.apply()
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
    def tokenize(self, text, **kw):
        self.text, self.kw = text, kw
        out = tok.tokenize_with_weights(text, **kw)
        self.tokens = [t for batch in out["qwen3vl_4b"] for t in batch]
        return out

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {}]]

    def images_in(self):
        return sum(1 for t, *_ in self.tokens if isinstance(t, dict) and t.get("type") == "image")

    def decoded(self):
        ids = [t for t, *_ in self.tokens if isinstance(t, int)]
        return tok.qwen3vl_4b.tokenizer.decode(ids)


class FakeVae:
    def __init__(self):
        self.shapes = []

    def encode(self, x):
        self.shapes.append(tuple(x.shape))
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
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
