<p align="center">
  <img src=".github/banner.jpg" alt="FIBO 2.0 for Forge Neo banner"/>
</p>

# 🖼️ FIBO 2 for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.6.2-brightgreen)](https://github.com/eduardoabreu81/fibo2-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate and edit with **[FIBO 2.0](https://huggingface.co/briaai/Fibo-2.0-dev)** by Bria inside Forge Neo, using the checkpoint, preset and Generate button you already know - text-to-image from a structured JSON caption or plain text, and image editing with Edit Turbo in img2img.

📖 The **[Wiki](https://github.com/eduardoabreu81/fibo2-forge-neo/wiki)** shows every feature with real pictures, how each was made and how long it took, and what works best.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual. If your Forge Neo learns FIBO 2.0 by itself, the extension steps aside and says so.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)
- [Wiki](https://github.com/eduardoabreu81/fibo2-forge-neo/wiki) - pictures, timings and tips

---

## 🆕 What's New

### v0.6.2 - Edits With Any Seed

- **Edits with the seed that made the picture come out right** - editing a picture with the seed and size that made it gave a harsher picture, and left an edit of the whole scene half done: asked for night, the sky went dark and the city below stayed in daylight. Any seed works now, on Forge Neo and on reForge. Edits with the same seed and settings as before come out different; text-to-image pictures stay the same, pixel for pixel
- **Day to night works** - the README used to say that Edit Turbo barely changes the light of a whole scene. The test behind that line had made the picture and the edit with the same seed

### v0.6.1 - Right Shift At Every Size On Current Forge Neo

- **Every picture size gets its own settings again** - since its December 13 update, Forge Neo no longer tells the extension how large the picture is, so every size was generated with the shift and RoPE scale of 1024x1024, Hires fix included. Fixed, also for the extra passes that Visage's refine and ADetailer run; older Forge Neo versions keep working ([#7](https://github.com/eduardoabreu81/fibo2-forge-neo/pull/7), thanks to [@aoleg](https://github.com/aoleg))
- **Reload UI keeps FIBO 2 on** - after Reload UI the extension took its own model for Forge Neo's native support and turned itself off ([#7](https://github.com/eduardoabreu81/fibo2-forge-neo/pull/7), thanks to [@aoleg](https://github.com/aoleg))
- **Edit Turbo in large pictures** - the README now recommends 8 steps or more above 1 MP: in a 2048x1536 test, 4 steps left plastic-looking skin and a fine weave over the picture

### v0.6.0 - Masked Edits And New Shapes On reForge

- **Masked edits on reForge** - in img2img Inpaint, paint the area, write the change and set Denoising strength to 1: the img2img picture is the one edited, with the painted area greyed out for the model, as on Forge Neo
- **New shapes on reForge** - in txt2img, a reference picture with other proportions than the size sliders is fitted inside and the model draws the sides; in img2img, **Resize and fill** gets its sides redrawn instead of stretched
- **Text pictures from the middle of the generation, on reForge** - as on Forge Neo, drawn with Bria's fonts, so accented words such as CAFÉ COM LEITE come out right
- **No "not verified" notice on reForge** - reForge lists the extension among its verified third-party scripts, so the "is not verified with third-party scripts" notice it writes on every generation of other families no longer names it
- **Forge Neo unchanged** - the same pictures as v0.5.0, pixel for pixel

Full version history: [Changelog](https://github.com/eduardoabreu81/fibo2-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🖼️ Native Generation

<p align="center"><img src=".github/images/text-to-image.jpg" alt="A Japanese woman in a cream trench coat on a Kyoto street at dusk, made with Dev, and Hatsune Miku singing on a concert stage, made with Edit Turbo from a VGL caption" width="720"></p>

- Runs inside txt2img and img2img - no separate tab, no extra environment
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- Uses the same autoencoder as FLUX.2 - if you have `flux2-vae`, you already have it
- On an RTX 2070 (8 GB) with the INT8 files: about 6 seconds a step for a 1024x1024 picture with Dev (5 minutes at its 50 steps), about 40 seconds with Edit Turbo at 4 steps

### 📝 Structured Captions

- FIBO 2.0 was trained on long JSON captions: `short_description`, `objects` (each with its description, location, size, pose...), `background_setting`, `lighting`, `aesthetics`, `photographic_characteristics`, `style_medium`, `text_render` and more - see [Bria's VGL docs](https://docs.bria.ai/vgl)
- Paste a JSON caption into the prompt; empty fields and scores are dropped, as in training
- Plain sentences work too
- Works with sd-dynamic-prompts on: it takes the `{ }` out of the caption before the model reads it, and FIBO 2 puts them back - the infotext shows the caption without its `{ }`, but the model gets it whole
- An empty negative prompt is the "null caption" the model was trained with - leave it empty

### 📍 Placing Things

<p align="center"><img src=".github/images/locations.jpg" alt="A red apple top-left and a blue mug bottom-right on a white table, and the same caption with the two locations swapped" width="720"></p>

- Each object of a caption has a `location` in words - `"top-left"`, `"center"`, `"bottom-right foreground"` - and a `relative_size` - `"small"`, `"medium"`, `"large within frame"`; the model puts things there
- Swap two locations and the things swap places

### 🔤 Text Rendering

<p align="center"><img src=".github/images/text-rendering.jpg" alt="A bakery sign that reads FIBO 2 ON FORGE NEO with a FRESH BREAD chalkboard, and a Brazilian bakery sign that reads PÃO DE QUEIJO with a CAFÉ COM LEITE chalkboard" width="720"></p>

- Put the words in `text_render`: `"text_render": [{"text": "OPEN 24H", "location": "center", ...}]`
- The text encoder sees a picture of each text from the middle of the generation on, as Bria's pipeline does
- Accented letters are drawn with the fonts Bria's training used (Aileron, DejaVu Sans), shipped with the extension: `CAFÉ COM LEITE` comes out right; a tilde can still land on the wrong letter now and then

### ✏️ Editing with Edit Turbo

<p align="center"><img src=".github/images/references.jpg" alt="A sleeping fox in the snow and a bakery front, and the fox from the first picture asleep on the bakery's sidewalk, made from both" width="720"></p>

- Put the picture in img2img, write what to change (`Add a red knitted scarf around the neck of the fox`) and set **Denoising strength** to 1 - everything you did not ask to change stays as it was
- Adding, removing and swapping things works best. Changing the light of the whole scene works too: in our day to night tests the sky, the city below and its windows all changed
- **Any seed works**, also the one that made the picture. With the same seed and size, an edit used to start from the very noise its picture grew from and came out harsh or half done. The extension now shuffles the noise of every edit; the same seed and picture still give the same edit

<p align="center"><img src=".github/images/edit-any-seed.jpg" alt="A fox courier flying over a fantasy city by day; the edit to night before, with a night sky over a city still in daylight; and the same edit now, the whole city dark with lit windows" width="900"></p>
<p align="center"><sub>"Change the day to night: a dark starry sky with a full moon, and the windows of the city lit...", with the seed that made the picture: the picture, the edit before version 0.6.2, and the edit now</sub></p>

- Or in txt2img: add the picture through ImageStitch; with a single picture the result comes out at about 1 megapixel in its proportions, as Wan2GP does (the console says which size it used). If the size sliders have other proportions, such as 16:9 for a portrait, the result keeps the sliders' size and the model fills in the sides - see [Changing the Shape](#-changing-the-shape). Turn both off under **Settings → Extensions → FIBO 2 → [FIBO 2] Reference Sets the Size** to keep the sliders' size with the picture cropped to it
- More pictures through ImageStitch: the img2img picture is `<image_1>`, the ones you add are `<image_2>`, `<image_3>`... - for example `Put the sleeping fox from <image_1> on the sidewalk in front of the bakery in <image_2>`
- Each extra picture is used at about 1 megapixel, as upstream does, so it costs time: on an RTX 2070 (8 GB) an edit with two pictures took about 10 minutes, against 40 seconds with one
- A JSON prompt can carry the instruction too: `{"edit_instruction": "...", "short_description": "...", ...}`
- Turn editing off under **Settings → Extensions → FIBO 2 → [FIBO 2] Enable Reference** for plain image-to-image
- Edit Turbo also makes pictures from text alone, in 4 steps without CFG

### 🖌️ Masked Edits

<p align="center"><img src=".github/images/masked-edit.jpg" alt="The woman in the cream trench coat, and the same picture with only the painted coat changed to a red wool coat" width="720"></p>

- Change only part of the picture with **Inpaint**: paint the area, write the change (`Change her trench coat to a bright red wool coat`) and set Denoising strength to 1
- The painted area is greyed out for the model, as in Bria's pipeline, and the rest of the picture stays as it was

### 🧩 Changing the Shape

<p align="center"><img src=".github/images/new-shape.jpg" alt="A portrait of a red-haired woman in a mustard sweater on a cobblestone street, and the same picture made 16:9, with more of the street and the shops drawn on both sides" width="720"></p>

- Give a picture another shape, such as a portrait made landscape: the picture keeps its place in the middle, the model draws the rest of the scene around it, and the person stays the same
- In txt2img: add the picture through ImageStitch and set the size sliders to the new shape (1424x800 for 16:9)
- In img2img: pick **Resize and fill** and set the new size; the sides it would fill with stretched edges are drawn by the model instead
- Say what to draw: `Extend the scene into the grey areas on both sides, continuing the cobblestone street and the old shop fronts. Keep the woman exactly as she is.`
- With Inpaint, the painted area and the sides change together; put the extension first in the prompt (`Extend the scene into the grey areas on both sides, and make her sweater dark green`), as with the other order Edit Turbo can leave one side grey
- Works with Dev too; Edit Turbo takes about 40 seconds on an RTX 2070 (8 GB)

### ⚡ Turbo LoRA

- Comfy-Org's turbo LoRA turns Dev into a 4-step model: download `fibo_2.0_turbo_lora_avg_rank_270_bf16` from the `loras` folder of [Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0), put it in `models/Lora` and add it to the prompt, for example `<lora:fibo_2.0_turbo_lora_avg_rank_270_bf16:1>`
- Set **Steps** to 4 and **CFG** to 1, as for Edit Turbo
- With the same seed, Dev with the LoRA gives nearly the same picture as Edit Turbo

### 🧩 Other LoRAs

- LoRAs made with diffusers / PEFT trainers load too, including those that train the attention layers under their diffusers names (`to_q`, `to_k`, `to_v`, `to_out.0`) - for example [ForceEdit](https://huggingface.co/ming0531/ForceEdit) for Edit Turbo, which keeps more of the original picture in an edit
- Put them in `models/Lora` and add them to the prompt as usual, for example `<lora:forceedit_fibo_20_edit_turbo:1>`

### ⚡ Fused Kernels

- The DiT block runs on [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)'s fused kernels, the ones ComfyUI uses for FIBO 2.0: each modulated norm is one pass, the q/k norms and RoPE are one pass, gated residuals are updated in place, and SwiGLU is folded into the INT8 GEMM that follows it
- **INT8 ConvRot safetensors** (`fibo2_*_int8_convrot`) get all of it, the SwiGLU fold included; **bf16 safetensors** get the norm, RoPE and residual fusions; **GGUF** loads as before and is not tuned for
- Runs on CUDA when Forge Neo computes in bf16 or float32; a card Forge Neo runs in float16 (RTX 20 series) keeps the previous path, unchanged
- The console says which path is active when the model first runs: `[FIBO 2] fused comfy-kitchen kernels: on (bfloat16), SwiGLU folded into the INT8 ConvRot GEMM: yes`
- **Settings → Extensions → FIBO 2 → [FIBO 2] Fused kernels** turns it off, for A/B pictures and timings, and for bug reports (the two paths give the same picture up to bf16 rounding)

### 📐 Large Pictures (RoPE scale)

- Above its 1 MP training size, FIBO 2 composes a wider scene: the larger the picture, the smaller the people and things in it. The shift this extension sets from the picture's size keeps bodies in proportion, so they do not stretch as they can in ComfyUI
- **Settings → Extensions → FIBO 2 → [FIBO 2] RoPE scale** (0.7 to 1) squeezes the image positions as ComfyUI's ScaleROPE node does, so a large picture keeps the framing of a 1 MP one; 0.75 to 0.8 suits 2 to 4 MP, and 1 (the default) changes nothing; the slider applies only with Auto off
- **[FIBO 2] RoPE scale: Auto** (on by default) sets the scale from each pass's size, Hires fix included, and ignores the slider: 1 up to 1 MP, then the square root of 1 MP over the picture's area, never below 0.8 (0.82 at 1.5 MP, 0.8 from about 1.56 MP up)
- **Edit Turbo needs more steps here**: at 2048x1536, 4 steps left plastic-looking skin and a fine weave over the picture; 8 steps brought the detail back and cut the weave by about half. For the cleanest result, stay near 1 MP at 4 steps and upscale afterwards
- Lower scales smear and merge fine detail (0.6 breaks pictures at any size), which is why the slider stops at 0.7; the console and the infotext (`FIBO 2 RoPE scale`, `FIBO 2 Hires RoPE scale`) say which scale a picture used

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Tells you which file is missing under **VAE / Text Encoder** instead of failing with a generic error
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads FIBO 2 itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file:

- Structured captions, the null caption and text rendering already work there (ComfyUI's FIBO 2 tokenizer does them)
- **Editing** - reForge's own **Reference images** field (up to three), sized as upstream sizes them, inside the edit JSON
- **JSON captions** survive sd-dynamic-prompts
- **Masked edits** - put the picture in img2img **Inpaint**, paint the area, write the change and set Denoising strength to 1, as on Forge Neo: the extension makes the img2img picture the picture to edit and greys the painted area out for the model. Leave **Reference images** empty; pictures you add there come after it (`<image_2>`...), and with more than one picture nothing is greyed out, as upstream. Without a painted area img2img stays reForge's plain image-to-image
- **Changing the shape** - in txt2img, one picture in **Reference images** with the size sliders set to other proportions (1424x800 for 16:9 from a portrait): the picture keeps its place in the middle and the model draws the sides. In img2img, **Resize and fill** with the new size: the sides it would fill with stretched edges are drawn by the model instead
- **Text rendering** - the text encoder sees the pictures of the `text_render` texts only from the middle of the generation on, as Bria's pipeline does, and accented letters are drawn with Bria's training fonts, as on Forge Neo

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/fibo2-forge-neo`
4. Click **Install** and restart the WebUI
5. Download the files from [Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0) and place them in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| FIBO 2.0 checkpoint | `fibo2_dev_int8_convrot` - or `fibo2_edit_turbo_int8_convrot` for Edit Turbo | `models/Stable-diffusion` |
| Qwen3-VL 4B text encoder | `qwen3vl_4b_int8_convrot` | `models/text_encoder` |
| FLUX.2 autoencoder | `flux2-vae` | `models/VAE` |

   GGUF checkpoints load too, in the same folder: [vantagewithai](https://huggingface.co/vantagewithai/Fibo-2.0-Dev-and-Edit-Turbo-ComfyUI-GGUF) (Dev and Edit Turbo) or [Abiray](https://huggingface.co/Abiray/Fibo-2.0-edit-turbo-GGUF) (Edit Turbo). Q4_K_M is about 5-6 GB instead of 8.4 GB.

   **W4A8** checkpoints, 4.9 GB, also go in the same folder: [eduardoabreu81/fibo-2.0-w4a8](https://huggingface.co/eduardoabreu81/fibo-2.0-w4a8) (Edit Turbo, and Dev not tested yet). They need v0.3.4 or newer, and run at full speed on RTX 30 series cards or newer; on older cards text-to-image is as fast as INT8, but edits take about twice as long.

6. Restart Forge Neo, so the new text encoder shows up in the list
7. Pick the **FIBO 2.0** UI preset (**fibo2** on an older Forge Neo), the checkpoint, and the text encoder and autoencoder under **VAE / Text Encoder**

> [!Note]
> Tested with the INT8 files of Dev and Edit Turbo, Abiray's Edit Turbo Q4_K_M GGUF and vantagewithai's Dev Q4_K_M GGUF, on an RTX 2070 (8 GB), Forge Neo 2.31: text-to-image at 1024x1024 and 1424x800, text rendering with accents, edits of one picture, of two (ImageStitch) and of a painted area (Inpaint), and the turbo LoRA with Dev in INT8 and in GGUF. The W4A8 Edit Turbo was tested on the same card with Forge Neo 2.33.1: text-to-image, an edit and a VGL caption. The BF16 Edit Turbo and the fused kernels of v0.2.0 ran on an AMD Radeon RX 7600M XT (8 GB, ROCm); on an NVIDIA card that computes in bf16 they have not been tested yet.

---

## ⚙️ Recommended Settings

| Model | Sampler | Schedule type | Steps | CFG |
| :--- | :--- | :--- | :--- | :--- |
| Dev | Euler | Simple | 50 | 5 |
| Edit Turbo | Euler | Simple | 4 | 1 |

The **FIBO 2.0** preset sets Dev's values; for Edit Turbo, or Dev with the turbo LoRA, set 4 steps (8 or more for [large pictures](#-large-pictures-rope-scale)) and CFG 1 - or change the preset's values in Forge's **Preset Editor** (on the **FIBO2** page of **Settings** on an older Forge Neo), and it keeps yours.

The shift follows the picture's size, as in Bria's pipeline: 1.15 at 1024x1024, more for bigger pictures, less for smaller ones - there is no Shift slider to set. FIBO 2.0 was trained at about 1 megapixel: 1024x1024, 1424x800, 800x1424... Use sides that are a multiple of 16.

---

## 💡 Tips

- Long, detailed captions are what the model knows best; a language model can turn a sentence into a VGL caption
- FIBO 2.0 does not know characters by name - "Hatsune Miku" gives an unrelated girl with the name written on the screens - but describe her (long turquoise twin tails, grey top with a turquoise tie, headset microphone...) and she comes out right
- For edits, use **Crop and resize** in img2img and set its size to about 1 megapixel in the picture's proportions (1024x1024 for a square picture, 1216x896 for a 4:3 one); at other sizes edits can zoom in on what changes or lose detail, and the console says which size to use. For a new shape, use **Resize and fill** instead
- New text encoder files appear in the list after a restart of Forge Neo
- Before uninstalling, switch the UI preset to another one

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[FIBO 2.0](https://huggingface.co/briaai/Fibo-2.0-dev)** by Bria - the model and its reference pipeline
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** by comfyanonymous and Comfy-Org - the FIBO 2.0 implementation this port follows ([PR #17240](https://github.com/Comfy-Org/ComfyUI/pull/17240)), and the INT8 files
- **[Qwen3-VL](https://huggingface.co/Qwen)** by the Qwen team - the text encoder
- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** by Comfy-Org - the fused kernels, and ComfyUI's FIBO 2.0 model for the way it uses them
- **[moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo)** PR #3 by RichyRich515 - the Forge-side pattern for the fused block

The FIBO 2.0 weights are © BRIA AI under the [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license: non-commercial use only. This extension does not include them.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Wiki](https://github.com/eduardoabreu81/fibo2-forge-neo/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/fibo2-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/fibo2-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
