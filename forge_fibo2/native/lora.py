# FIBO 2 support for Forge Neo
# FIBO 2 LoRAs on Forge's own LoRA path. The DiT keeps ComfyUI's module names, so Forge's generic key map already
# matches "diffusion_model.<layer>" (the Comfy-Org turbo LoRA's format, norms' diffs included) and
# "lora_unet_<layer>"; this adds the "transformer." prefix and bare layer names other trainers write, and, since the
# Comfy-Org files fuse what diffusers keeps apart, sends diffusers / PEFT LoRAs to their slice of the fused weight:
# w1 / w3 to w13, to_q / to_k / to_v to the self-attention's qkv, to_k / to_v to to_kv, and to_out.0 to the out
# projection.
#
# The hook wraps model_lora_keys_unet where sd_forge_lora (Forge's built-in LoRA extension) and backend.patcher.lora
# hold it, and only adds keys for a FIBO 2 DiT; everything else gets Forge's map untouched.

import sys

# fused weight -> the split modules diffusers / PEFT trainers name, in the order the rows are stacked
FUSED = {
    "w13": ("w1", "w3"),
    "qkv": ("to_q", "to_k", "to_v"),
    "to_kv": ("to_k", "to_v"),
}
# diffusers' name for an attention's out projection (a ModuleList, hence the ".0")
OUT_PROJECTIONS = ("out", "to_out")
_hooked = False


def _split_targets(layer, key, state_dict) -> list:
    """The diffusers names that reach layer: the slices of a fused weight, or to_out.0 for an out projection."""
    if not key.endswith(".weight"):
        return []
    base, _, leaf = layer.rpartition(".")
    if leaf in FUSED:
        names = FUSED[leaf]
        size = state_dict[key].shape[0] // len(names)
        return [(f"{base}.{name}", (key, (0, i * size, size))) for i, name in enumerate(names)]
    if leaf in OUT_PROJECTIONS and base.endswith("attention"):
        return [(f"{base}.to_out.0", key)]
    return []


def fibo2_lora_keys(state_dict) -> dict:
    """LoRA key -> model key, or (model key, (dim, offset, size)) for a slice of a fused weight (w13, qkv, to_kv)."""
    key_map = {}
    for key in state_dict:
        if not key.startswith("diffusion_model."):
            continue
        layer = key[len("diffusion_model."):]
        if layer.endswith(".weight"):
            layer = layer[: -len(".weight")]
        targets = [(layer, key)] + _split_targets(layer, key, state_dict)
        for name, to in targets:
            for alias in (f"transformer.{name}", name, f"lycoris_{name.replace('.', '_')}"):
                key_map.setdefault(alias, to)
            key_map.setdefault(f"diffusion_model.{name}", to)
            key_map.setdefault(f"lora_unet_{name.replace('.', '_')}", to)
    return key_map


def _is_fibo2(model) -> bool:
    from .transformer import Fibo2DiT

    return isinstance(getattr(model, "diffusion_model", None), Fibo2DiT)


def _wrap(original):
    if getattr(original, "_fibo2", False):
        return original

    def model_lora_keys_unet(model, key_map=None):
        key_map = original(model, {} if key_map is None else key_map)
        if _is_fibo2(model):
            for alias, to in fibo2_lora_keys(model.state_dict()).items():
                key_map.setdefault(alias, to)
        return key_map

    model_lora_keys_unet._fibo2 = True
    return model_lora_keys_unet


def install() -> bool:
    """Wrap the key map in backend.patcher.lora and, once it is imported, in sd_forge_lora's networks."""
    global _hooked
    from backend.patcher import lora as forge_lora

    forge_lora.model_lora_keys_unet = _wrap(forge_lora.model_lora_keys_unet)
    networks = sys.modules.get("networks")
    if networks is None or not hasattr(networks, "model_lora_keys_unet"):
        return False
    networks.model_lora_keys_unet = _wrap(networks.model_lora_keys_unet)
    _hooked = True
    return True


def ensure_installed() -> None:
    if not _hooked:
        install()
