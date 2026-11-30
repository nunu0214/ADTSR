from __future__ import annotations

import glob
import os
import sys
import time
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    ZImageTransformer2DModel,
)

TILE_BLEND_MODES = ("gaussian", "cosine", "valid_center")

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def make_generator(device, seed: int) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def encode_images(
    pixels: torch.Tensor,
    vae: torch.nn.Module,
    weight_dtype,
    generator: torch.Generator | None = None,
):
    dist = vae.encode(pixels.to(vae.dtype)).latent_dist
    if generator is not None:
        pixel_latents = dist.sample(generator=generator)
    else:
        pixel_latents = dist.sample()
    pixel_latents = (pixel_latents - vae.config.shift_factor) * vae.config.scaling_factor
    return pixel_latents.to(weight_dtype)


def decode_latents(latents: torch.Tensor, vae: torch.nn.Module):
    z = (latents.to(vae.dtype) / vae.config.scaling_factor) + vae.config.shift_factor
    return vae.decode(z, return_dict=False)[0]


def expand_prompt_embeds(prompt_embeds: List[torch.Tensor], batch_size: int):
    if len(prompt_embeds) == 1 and batch_size > 1:
        return prompt_embeds * batch_size
    if len(prompt_embeds) != batch_size:
        raise ValueError(
            f"prompt_embeds length {len(prompt_embeds)} != batch_size {batch_size}"
        )
    return prompt_embeds


def resolve_adapter_dir(lora_path: str, name: str) -> str:
    """Find directory that contains adapter_config.json for a named adapter."""
    candidates = [
        os.path.join(lora_path, name, name),
        os.path.join(lora_path, name),
        lora_path,
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "adapter_config.json")):
            return c
    raise FileNotFoundError(
        f"Cannot find LoRA adapter '{name}' under {lora_path}. Tried: {candidates}"
    )


def try_resolve_adapter_dir(lora_path: str, name: str):
    """Like resolve_adapter_dir, but returns None if missing."""
    try:
        return resolve_adapter_dir(lora_path, name)
    except FileNotFoundError:
        return None


def list_image_paths(txt_or_dir_paths: Union[str, Sequence[str]]) -> List[str]:
    """Collect image paths from dirs and/or .txt lists."""
    if isinstance(txt_or_dir_paths, str):
        txt_or_dir_paths = [txt_or_dir_paths]
    paths: List[str] = []
    for p in txt_or_dir_paths:
        if p is None:
            continue
        p = str(p)
        if not p:
            continue
        if p.endswith(".txt") and os.path.isfile(p):
            with open(p, "r") as f:
                paths.extend([l.strip() for l in f if l.strip()])
        elif os.path.isdir(p):
            paths.extend(
                sorted(
                    glob.glob(f"{p}/*.png")
                    + glob.glob(f"{p}/*.jpg")
                    + glob.glob(f"{p}/*.jpeg")
                    + glob.glob(f"{p}/*.PNG")
                    + glob.glob(f"{p}/*.JPG")
                    + glob.glob(f"{p}/*.JPEG")
                )
            )
        elif os.path.isfile(p):
            paths.append(p)
        else:
            raise FileNotFoundError(f"val path not found: {p}")
    # unique keep order
    seen = set()
    out = []
    for x in paths:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def gaussian_tile_weights(tile_width, tile_height, nbatches, channels, device, dtype):
    from numpy import exp, pi, sqrt

    var = 0.01
    midpoint = (tile_width - 1) / 2
    x_probs = [
        exp(-(x - midpoint) * (x - midpoint) / (tile_width * tile_width) / (2 * var))
        / sqrt(2 * pi * var)
        for x in range(tile_width)
    ]
    midpoint = tile_height / 2
    y_probs = [
        exp(-(y - midpoint) * (y - midpoint) / (tile_height * tile_height) / (2 * var))
        / sqrt(2 * pi * var)
        for y in range(tile_height)
    ]
    weights = np.outer(y_probs, x_probs)
    return torch.tile(
        torch.tensor(weights, device=device, dtype=dtype),
        (nbatches, channels, 1, 1),
    )


def cosine_tile_weights(tile_width, tile_height, nbatches, channels, device, dtype):
    """Separable sin^2 window; gentler edges than gaussian var=0.01."""
    def _cos_1d(n: int) -> np.ndarray:
        if n <= 1:
            return np.ones((n,), dtype=np.float32)
        t = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
        return np.sin(np.pi * t) ** 2

    weights = np.outer(_cos_1d(tile_height), _cos_1d(tile_width))
    return torch.tile(
        torch.tensor(weights, device=device, dtype=dtype),
        (nbatches, channels, 1, 1),
    )


def normalize_tile_blend(tile_blend: str | None) -> str:
    if tile_blend is None:
        return "gaussian"
    key = str(tile_blend).strip().lower().replace("-", "_")
    aliases = {
        "gaussian": "gaussian",
        "gauss": "gaussian",
        "cosine": "cosine",
        "cos": "cosine",
        "hann": "cosine",
        "valid_center": "valid_center",
        "valid": "valid_center",
        "center": "valid_center",
        "context": "valid_center",
        "halo": "valid_center",
    }
    if key not in aliases:
        raise ValueError(
            f"Unknown tile_blend={tile_blend!r}; choose from {TILE_BLEND_MODES}"
        )
    return aliases[key]


def predict_velocity_zimage(
    transformer,
    lq_latent: torch.Tensor,
    prompt_embeds: List[torch.Tensor],
    timestep_value: torch.Tensor,
):
    """Z-Image one-step velocity: v = -transformer(...), with official t convention."""
    bsz = lq_latent.shape[0]
    model_dtype = next(transformer.parameters()).dtype
    latent_model_input = lq_latent.to(dtype=model_dtype).unsqueeze(2)
    latent_model_input_list = list(latent_model_input.unbind(dim=0))

    t = timestep_value.expand(bsz).to(device=lq_latent.device)
    timestep = (1000.0 - t) / 1000.0

    pe = expand_prompt_embeds(prompt_embeds, bsz)
    pe = [p.to(device=lq_latent.device, dtype=model_dtype) for p in pe]

    model_out_list = transformer(
        latent_model_input_list,
        timestep,
        pe,
        return_dict=False,
    )[0]
    model_pred = torch.stack([o for o in model_out_list], dim=0).squeeze(2)
    return -model_pred


def normalize_tile_order(tile_order: str | None) -> str:
    """
    Normalize scan-order aliases to 'col' or 'row'.

    col (default): top→bottom within each column, then left→right
    row: left→right within each row, then top→bottom
    """
    if tile_order is None:
        return "col"
    key = str(tile_order).strip().lower().replace("-", "_")
    aliases_col = {
        "col",
        "column",
        "col_major",
        "tb_lr",
        "top_bottom",
        "top2bottom",
    }
    aliases_row = {
        "row",
        "row_major",
        "lr_tb",
        "left_right",
        "left2right",
    }
    if key in aliases_col:
        return "col"
    if key in aliases_row:
        return "row"
    raise ValueError(
        f"Unknown tile_order={tile_order!r}; use 'col' (top→bottom then left→right) "
        f"or 'row' (left→right then top→bottom)"
    )


def iter_latent_tile_offsets(
    h: int,
    w: int,
    tile_size: int,
    tile_overlap: int,
    tile_order: str = "col",
):
    """
    Yield (ofs_x, ofs_y) in the same order as tiled_latent_velocity.

    tile_order:
      - col (default): outer loop x, inner y  → 先上下、再左右
      - row: outer loop y, inner x  → 先左右、再上下
    """
    tile_size = min(int(tile_size), min(h, w))
    tile_overlap = min(int(tile_overlap), tile_size // 2 if tile_size > 1 else 0)
    order = normalize_tile_order(tile_order)

    grid_x = 0
    cur_x = 0
    while cur_x < w:
        cur_x = max(grid_x * tile_size - tile_overlap * grid_x, 0) + tile_size
        grid_x += 1

    grid_y = 0
    cur_y = 0
    while cur_y < h:
        cur_y = max(grid_y * tile_size - tile_overlap * grid_y, 0) + tile_size
        grid_y += 1

    def _ofs(ix: int, iy: int):
        ofs_x = max(ix * tile_size - tile_overlap * ix, 0)
        ofs_y = max(iy * tile_size - tile_overlap * iy, 0)
        if ix == grid_x - 1:
            ofs_x = w - tile_size
        if iy == grid_y - 1:
            ofs_y = h - tile_size
        return ofs_x, ofs_y

    if order == "col":
        for ix in range(grid_x):
            for iy in range(grid_y):
                yield _ofs(ix, iy)
    else:
        for iy in range(grid_y):
            for ix in range(grid_x):
                yield _ofs(ix, iy)


def tiled_latent_velocity(
    transformer,
    lq_latent: torch.Tensor,
    prompt_embeds: List[torch.Tensor],
    timestep_value: torch.Tensor,
    tile_size: int,
    tile_overlap: int,
    tile_prompt_embeds=None,
    tile_order: str = "col",
    tile_blend: str = "gaussian",
    tile_context: int = 0,
):
    """
    Tiled velocity prediction in latent space.

    tile_blend:
      - gaussian / cosine: weighted blend of overlapping tile predictions
      - valid_center: expand each tile by `tile_context` on each side (reflect
        pad), run DiT on the expanded crop, write only the center tile_size
        region (uniform average where valid regions overlap)
    """
    _, c, h, w = lq_latent.shape
    tile_size = min(int(tile_size), min(h, w))
    tile_overlap = min(int(tile_overlap), tile_size // 2 if tile_size > 1 else 0)
    blend = normalize_tile_blend(tile_blend)
    context = max(int(tile_context), 0)

    offsets = list(
        iter_latent_tile_offsets(h, w, tile_size, tile_overlap, tile_order=tile_order)
    )
    if tile_prompt_embeds is not None and len(tile_prompt_embeds) != len(offsets):
        raise ValueError(
            f"tile_prompt_embeds length {len(tile_prompt_embeds)} != "
            f"num tiles {len(offsets)}"
        )

    noise_pred = torch.zeros_like(lq_latent)
    contributors = torch.zeros_like(lq_latent)

    if blend in ("gaussian", "cosine"):
        if blend == "gaussian":
            tile_weights = gaussian_tile_weights(
                tile_size, tile_size, 1, c, lq_latent.device, lq_latent.dtype
            )
        else:
            tile_weights = cosine_tile_weights(
                tile_size, tile_size, 1, c, lq_latent.device, lq_latent.dtype
            )
        for idx, (ofs_x, ofs_y) in enumerate(offsets):
            input_tile = lq_latent[
                :, :, ofs_y : ofs_y + tile_size, ofs_x : ofs_x + tile_size
            ]
            pe = (
                tile_prompt_embeds[idx]
                if tile_prompt_embeds is not None
                else prompt_embeds
            )
            model_out = predict_velocity_zimage(
                transformer, input_tile, pe, timestep_value
            ).to(dtype=lq_latent.dtype)
            ys, ye = ofs_y, ofs_y + tile_size
            xs, xe = ofs_x, ofs_x + tile_size
            noise_pred[:, :, ys:ye, xs:xe] += model_out * tile_weights
            contributors[:, :, ys:ye, xs:xe] += tile_weights
        return noise_pred / contributors

    # valid_center: DiT sees halo context; only center tile_size is written
    if context > 0:
        # unpadded (y,x) -> padded (y+C, x+C); expanded read TL = (y, x) in padded
        padded = F.pad(
            lq_latent, (context, context, context, context), mode="reflect"
        )
    else:
        padded = lq_latent

    for idx, (ofs_x, ofs_y) in enumerate(offsets):
        pe = tile_prompt_embeds[idx] if tile_prompt_embeds is not None else prompt_embeds
        if context > 0:
            input_tile = padded[
                :,
                :,
                ofs_y : ofs_y + tile_size + 2 * context,
                ofs_x : ofs_x + tile_size + 2 * context,
            ]
        else:
            input_tile = lq_latent[
                :, :, ofs_y : ofs_y + tile_size, ofs_x : ofs_x + tile_size
            ]
        model_out = predict_velocity_zimage(
            transformer, input_tile, pe, timestep_value
        ).to(dtype=lq_latent.dtype)
        if context > 0:
            model_out = model_out[
                :,
                :,
                context : context + tile_size,
                context : context + tile_size,
            ]
        ys, ye = ofs_y, ofs_y + tile_size
        xs, xe = ofs_x, ofs_x + tile_size
        noise_pred[:, :, ys:ye, xs:xe] += model_out
        contributors[:, :, ys:ye, xs:xe] += 1

    return noise_pred / contributors


@torch.no_grad()
def omgsr_z_predict(
    lq_img: torch.Tensor,
    encode_vae,
    decode_vae,
    transformer,
    prompt_embeds: List[torch.Tensor],
    timestep_value: torch.Tensor,
    sigma_t: float,
    weight_dtype,
    tile_size_latent: int,
    tile_overlap_latent: int,
    tile_prompt_embeds=None,
    generator: torch.Generator | None = None,
    disable_latent_tiling: bool = False,
    tile_order: str = "col",
    tile_blend: str = "gaussian",
    tile_context: int = 0,
):
    """
    Full SR forward for one BCHW image in [-1, 1].
    Encodes with encode_vae, tiled DiT, decodes with decode_vae.
    """
    lq_latent = encode_images(lq_img, encode_vae, weight_dtype, generator=generator)
    _, _, h, w = lq_latent.shape
    if disable_latent_tiling or h * w <= tile_size_latent * tile_size_latent:
        pe = (
            tile_prompt_embeds[0]
            if tile_prompt_embeds is not None and len(tile_prompt_embeds) > 0
            else prompt_embeds
        )
        velocity = predict_velocity_zimage(
            transformer, lq_latent, pe, timestep_value
        )
    else:
        velocity = tiled_latent_velocity(
            transformer,
            lq_latent,
            prompt_embeds,
            timestep_value,
            tile_size_latent,
            tile_overlap_latent,
            tile_prompt_embeds=tile_prompt_embeds,
            tile_order=tile_order,
            tile_blend=tile_blend,
            tile_context=tile_context,
        )
    latents = lq_latent - float(sigma_t) * velocity.to(dtype=lq_latent.dtype)
    return decode_latents(latents, decode_vae)


@torch.no_grad()
def omgsr_z_dit_step(
    latents: torch.Tensor,
    transformer,
    prompt_embeds: List[torch.Tensor],
    timestep_value: torch.Tensor,
    sigma_t: float,
    tile_size_latent: int,
    tile_overlap_latent: int,
    tile_prompt_embeds=None,
    disable_latent_tiling: bool = False,
    tile_order: str = "col",
    tile_blend: str = "gaussian",
    tile_context: int = 0,
):
    """One DiT refine step in latent space: z <- z - sigma * v(z)."""
    _, _, h, w = latents.shape
    if disable_latent_tiling or h * w <= tile_size_latent * tile_size_latent:
        pe = (
            tile_prompt_embeds[0]
            if tile_prompt_embeds is not None and len(tile_prompt_embeds) > 0
            else prompt_embeds
        )
        velocity = predict_velocity_zimage(transformer, latents, pe, timestep_value)
    else:
        velocity = tiled_latent_velocity(
            transformer,
            latents,
            prompt_embeds,
            timestep_value,
            tile_size_latent,
            tile_overlap_latent,
            tile_prompt_embeds=tile_prompt_embeds,
            tile_order=tile_order,
            tile_blend=tile_blend,
            tile_context=tile_context,
        )
    return latents - float(sigma_t) * velocity.to(dtype=latents.dtype)


@torch.no_grad()
def omgsr_z_predict_latent_passes(
    lq_img: torch.Tensor,
    encode_vae,
    decode_vae,
    transformer,
    prompt_embeds: List[torch.Tensor],
    timestep_value: torch.Tensor,
    sigma_t: float,
    weight_dtype,
    tile_size_latent: int,
    tile_overlap_latent: int,
    num_passes: int = 2,
    tile_prompt_embeds=None,
    generator: torch.Generator | None = None,
    disable_latent_tiling: bool = False,
    tile_order: str = "col",
    return_intermediate: bool = False,
    transformers=None,
    timestep_values=None,
    sigma_ts=None,
    tile_blend: str = "gaussian",
    tile_context: int = 0,
):
    """
    Encode once, run DiT `num_passes` times in latent space (no mid decode),
    then decode once. Optionally return intermediate decoded previews.

    Per-pass overrides (length must equal num_passes when provided):
      transformers / timestep_values / sigma_ts
    """
    if num_passes < 1:
        raise ValueError(f"num_passes must be >= 1, got {num_passes}")

    def _as_list(values, single, name):
        if values is None:
            return [single] * num_passes
        if len(values) != num_passes:
            raise ValueError(
                f"{name} length ({len(values)}) must equal num_passes ({num_passes})"
            )
        return list(values)

    tr_list = _as_list(transformers, transformer, "transformers")
    tv_list = _as_list(timestep_values, timestep_value, "timestep_values")
    sg_list = _as_list(sigma_ts, sigma_t, "sigma_ts")

    latents = encode_images(lq_img, encode_vae, weight_dtype, generator=generator)
    intermediates = []
    for pass_idx in range(num_passes):
        latents = omgsr_z_dit_step(
            latents,
            tr_list[pass_idx],
            prompt_embeds,
            tv_list[pass_idx],
            sg_list[pass_idx],
            tile_size_latent,
            tile_overlap_latent,
            tile_prompt_embeds=tile_prompt_embeds,
            disable_latent_tiling=disable_latent_tiling,
            tile_order=tile_order,
            tile_blend=tile_blend,
            tile_context=tile_context,
        )
        if return_intermediate and pass_idx < num_passes - 1:
            intermediates.append(decode_latents(latents, decode_vae))

    pred = decode_latents(latents, decode_vae)
    if return_intermediate:
        return pred, intermediates
    return pred


class ADTSR_Z_Infer(torch.nn.Module):
    def __init__(
        self,
        zimage_path,
        lora_path,
        device,
        weight_dtype=torch.bfloat16,
        mid_timestep=750,
        process_size=512,
        enable_vae_tiling=True,
    ):
        super().__init__()
        self.device = device
        self.weight_dtype = weight_dtype
        self.mid_timestep = int(mid_timestep)
        self.process_size = int(process_size)

        vae = AutoencoderKL.from_pretrained(
            zimage_path, subfolder="vae", torch_dtype=weight_dtype
        )
        transformer = ZImageTransformer2DModel.from_pretrained(
            zimage_path, subfolder="transformer", torch_dtype=weight_dtype
        )
        vae.requires_grad_(False)
        transformer.requires_grad_(False)

        print("Loading adapters...")
        vae_adapter = try_resolve_adapter_dir(lora_path, "vae_encoder_adapter")
        dit_adapter = resolve_adapter_dir(lora_path, "zimage_adapter")
        if vae_adapter is not None:
            print(f"Loading VAE encoder LoRA from {vae_adapter}")
            vae.encoder = PeftModel.from_pretrained(vae.encoder, vae_adapter, is_trainable=False)
            vae.encoder.merge_and_unload()
        else:
            print(
                f"No VAE encoder LoRA under {lora_path} "
                f"(missing vae_encoder_adapter); using base VAE."
            )
        print(f"Loading Z-Image LoRA from {dit_adapter}")
        transformer = PeftModel.from_pretrained(transformer, dit_adapter, is_trainable=False)
        transformer.merge_and_unload()

        vae.to(device=device)
        transformer.to(device=device)
        if enable_vae_tiling:
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()

        self.vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)

        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            zimage_path, subfolder="scheduler"
        )
        image_seq_len = (self.process_size // self.vae_scale_factor // 2) * (
            self.process_size // self.vae_scale_factor // 2
        )
        mu = calculate_shift(
            image_seq_len,
            scheduler.config.get("base_image_seq_len", 256),
            scheduler.config.get("max_image_seq_len", 4096),
            scheduler.config.get("base_shift", 0.5),
            scheduler.config.get("max_shift", 1.15),
        )
        scheduler.set_timesteps(1000, device=device, mu=mu)
        self.scheduler = scheduler
        self.timestep_value, self.sigma_t = self.resolve_timestep_sigma(self.mid_timestep)
        print(
            f"OMGSR-Z mid-timestep index={self.mid_timestep}, "
            f"t={float(self.timestep_value):.4f}, sigma={self.sigma_t:.6f}, "
            f"mu={mu:.4f}, process_size={self.process_size}, seq_len={image_seq_len}"
        )

        vae.eval()
        transformer.eval()
        self.vae = vae
        self.transformer = transformer
        self.latent_channels = int(vae.config.latent_channels)

    def resolve_timestep_sigma(self, mid_timestep: int):
        mid = int(mid_timestep)
        if mid < 0 or mid >= len(self.scheduler.timesteps):
            raise ValueError(
                f"mid_timestep={mid} out of range "
                f"(schedule length={len(self.scheduler.timesteps)})"
            )
        return self.scheduler.timesteps[mid], float(self.scheduler.sigmas[mid].item())

    @torch.no_grad()
    def forward(
        self,
        lq_img,
        prompt_embeds,
        tile_size,
        tile_overlap,
        tile_prompt_embeds=None,
        generator: torch.Generator | None = None,
        disable_latent_tiling: bool = False,
        tile_order: str = "col",
        tile_blend: str = "gaussian",
        tile_context: int = 0,
    ):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        mode = "Full Latent" if disable_latent_tiling else "Tiled Latent"
        order = normalize_tile_order(tile_order)
        blend = normalize_tile_blend(tile_blend)
        ctx = max(int(tile_context), 0)
        print(
            f"[{mode}]: input {lq_img.shape[-2]}x{lq_img.shape[-1]}, "
            f"latent tile={tile_size}, overlap={tile_overlap}, "
            f"tile_order={order}, tile_blend={blend}, tile_context={ctx}"
        )
        pred_img = omgsr_z_predict(
            lq_img=lq_img,
            encode_vae=self.vae,
            decode_vae=self.vae,
            transformer=self.transformer,
            prompt_embeds=prompt_embeds,
            timestep_value=self.timestep_value,
            sigma_t=self.sigma_t,
            weight_dtype=self.weight_dtype,
            tile_size_latent=tile_size,
            tile_overlap_latent=tile_overlap,
            tile_prompt_embeds=tile_prompt_embeds,
            generator=generator,
            disable_latent_tiling=disable_latent_tiling,
            tile_order=order,
            tile_blend=blend,
            tile_context=ctx,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time() - start_time
        print(f"Inference time per image: {t}s")
        return pred_img, t

    @torch.no_grad()
    def forward_latent_passes(
        self,
        lq_img,
        prompt_embeds,
        tile_size,
        tile_overlap,
        num_passes: int = 2,
        tile_prompt_embeds=None,
        generator: torch.Generator | None = None,
        disable_latent_tiling: bool = False,
        tile_order: str = "col",
        return_intermediate: bool = False,
        transformers=None,
        timestep_values=None,
        sigma_ts=None,
        encode_vae=None,
        decode_vae=None,
        mid_timesteps=None,
        tile_blend: str = "gaussian",
        tile_context: int = 0,
    ):
        """Encode once → DiT x num_passes in latent → decode once.

        Optional per-pass overrides: transformers / timestep_values / sigma_ts /
        mid_timesteps (resolved via this model's scheduler when timestep lists
        are omitted).
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()

        if mid_timesteps is not None and (
            timestep_values is None or sigma_ts is None
        ):
            if len(mid_timesteps) != num_passes:
                raise ValueError(
                    f"mid_timesteps length ({len(mid_timesteps)}) must equal "
                    f"num_passes ({num_passes})"
                )
            resolved_tv = []
            resolved_sg = []
            for mid in mid_timesteps:
                tv, sg = self.resolve_timestep_sigma(mid)
                resolved_tv.append(tv)
                resolved_sg.append(sg)
            if timestep_values is None:
                timestep_values = resolved_tv
            if sigma_ts is None:
                sigma_ts = resolved_sg

        mode = "Full Latent" if disable_latent_tiling else "Tiled Latent"
        order = normalize_tile_order(tile_order)
        blend = normalize_tile_blend(tile_blend)
        ctx = max(int(tile_context), 0)
        mid_desc = (
            f", mid={list(mid_timesteps)}"
            if mid_timesteps is not None
            else ""
        )
        print(
            f"[{mode} x{num_passes} passes{mid_desc}]: "
            f"input {lq_img.shape[-2]}x{lq_img.shape[-1]}, "
            f"latent tile={tile_size}, overlap={tile_overlap}, "
            f"tile_order={order}, tile_blend={blend}, tile_context={ctx}"
        )
        out = omgsr_z_predict_latent_passes(
            lq_img=lq_img,
            encode_vae=encode_vae if encode_vae is not None else self.vae,
            decode_vae=decode_vae if decode_vae is not None else self.vae,
            transformer=self.transformer,
            prompt_embeds=prompt_embeds,
            timestep_value=self.timestep_value,
            sigma_t=self.sigma_t,
            weight_dtype=self.weight_dtype,
            tile_size_latent=tile_size,
            tile_overlap_latent=tile_overlap,
            num_passes=num_passes,
            tile_prompt_embeds=tile_prompt_embeds,
            generator=generator,
            disable_latent_tiling=disable_latent_tiling,
            tile_order=order,
            return_intermediate=return_intermediate,
            transformers=transformers,
            timestep_values=timestep_values,
            sigma_ts=sigma_ts,
            tile_blend=blend,
            tile_context=ctx,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time() - start_time
        print(f"Inference time per image ({num_passes} latent passes): {t}s")
        if return_intermediate:
            pred_img, intermediates = out
            return pred_img, intermediates, t
        return out, t
