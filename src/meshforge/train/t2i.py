"""Text -> image front-end for the via_image text-to-3D path.

MESHFORGE_T2I=diffusers            built-in diffusers pipeline (MESHFORGE_T2I_MODEL, default FLUX.1-schnell, Apache-2.0)
MESHFORGE_T2I=module:function      your own  function(prompt: str, seed: int) -> PNG bytes
Check the license of whichever image model you choose: it governs commercial use of what it produces.
"""
from __future__ import annotations

import importlib
import io
import os

TEMPLATE = "{prompt}, a single object, centered, three-quarter front view, studio lighting, plain white background, high detail, 3D render"
_pipe = None


def build_prompt(prompt: str) -> str:
    return TEMPLATE.format(prompt=prompt.strip().rstrip("."))


def _diffusers(prompt: str, seed: int) -> bytes:
    global _pipe
    import torch
    from diffusers import DiffusionPipeline
    if _pipe is None:
        _pipe = DiffusionPipeline.from_pretrained(os.environ.get("MESHFORGE_T2I_MODEL", "black-forest-labs/FLUX.1-schnell"), torch_dtype=torch.bfloat16)
        _pipe.enable_model_cpu_offload()  # fits free-tier GPUs, slower
    gen = torch.Generator("cpu").manual_seed(seed)
    img = _pipe(build_prompt(prompt), num_inference_steps=4, guidance_scale=0.0, generator=gen, height=768, width=768).images[0]
    try:  # optional: cleaner cut-out than relying on the white background
        from rembg import remove
        img = remove(img)
    except ImportError:
        pass
    buf = io.BytesIO(); img.save(buf, "PNG")
    return buf.getvalue()


def text_to_image(prompt: str, seed: int = 0) -> bytes:
    hook = os.environ.get("MESHFORGE_T2I")
    if not hook:
        raise RuntimeError("set MESHFORGE_T2I=diffusers or module:function")
    if hook == "diffusers":
        return _diffusers(prompt, seed)
    mod, fn = hook.split(":")
    return getattr(importlib.import_module(mod), fn)(prompt, seed)
