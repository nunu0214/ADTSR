"""FLUX.3 推理所需的 latent、位置编码和 Qwen3-VL 文本编码工具。"""
from __future__ import annotations

import math

import torch

TEXT_PAD_MULTIPLE = 80
MAX_SEQUENCE_LENGTH = 8192
TEXT_OUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
IMAGE_ROPE_SCALE = 0.5
FLOW_SHIFT = 6.93


def patchify_latents(latents: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,C*4,H//2,W//2)。"""
    b, c, h, w = latents.shape
    if h % 2 or w % 2:
        raise ValueError(f"latent H/W must be even for patchify, got {h}x{w}")
    latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
    """patchify_latents 的逆操作。"""
    b, c, h, w = latents.shape
    latents = latents.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1)


def unpack_latents(latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    b, _, c = latents.shape
    return latents.permute(0, 2, 1).reshape(b, c, height, width)


def bn_stats(vae):
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    return mean, std


def encode_images(pixels: torch.Tensor, vae) -> torch.Tensor:
    """RGB [-1,1] -> BatchNorm 归一化的 patchified latent。"""
    latent = vae.encode(pixels.to(vae.dtype)).latent_dist.sample()
    latent = patchify_latents(latent.float())
    mean, std = bn_stats(vae)
    return (latent - mean.to(latent.device)) / std.to(latent.device)


def decode_latents(latents: torch.Tensor, vae) -> torch.Tensor:
    mean, std = bn_stats(vae)
    z = latents.float() * std.to(latents.device) + mean.to(latents.device)
    return vae.decode(unpatchify_latents(z).to(vae.dtype)).sample


def prepare_latent_ids(height: int, width: int, device, image_rope_scale=IMAGE_ROPE_SCALE):
    ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(height), torch.arange(width), torch.arange(1)
    ).to(dtype=torch.float32)
    ids[:, 1:3] = ids[:, 1:3] * image_rope_scale
    return ids.to(device)


def prepare_text_ids(seq_len: int, device):
    ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(seq_len)
    )
    return ids.to(dtype=torch.float32).to(device)


@torch.no_grad()
def get_qwen3vl_prompt_embeds(
    text_encoder,
    processor,
    prompt,
    device,
    dtype,
    text_out_layers=None,
    max_sequence_length=None,
    pad_to=None,
):
    """与训练侧一致：多层 hidden states 堆叠，padding position id 置 1。"""
    text_out_layers = text_out_layers or TEXT_OUT_LAYERS
    max_sequence_length = max_sequence_length or MAX_SEQUENCE_LENGTH
    prompt = [prompt] if isinstance(prompt, str) else list(prompt)
    tokenizer = getattr(processor, "tokenizer", processor)
    texts = [
        processor.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompt
    ]
    real_lengths = [
        tokenizer(t, return_tensors="pt", truncation=True,
                  max_length=max_sequence_length)["input_ids"].shape[1]
        for t in texts
    ]
    padded_length = min(
        math.ceil(max(real_lengths) / TEXT_PAD_MULTIPLE) * TEXT_PAD_MULTIPLE,
        max_sequence_length,
    )
    if pad_to is not None:
        padded_length = min(max(padded_length, int(pad_to)), max_sequence_length)

    enc = tokenizer(
        texts, return_tensors="pt", padding="max_length", padding_side="right",
        truncation=True, max_length=padded_length,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    position_ids = torch.arange(padded_length, device=device)[None].masked_fill(
        attention_mask == 0, 1
    )
    out = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_hidden_states=True,
        use_cache=False,
    )
    stacked = torch.stack([out.hidden_states[k] for k in text_out_layers], dim=1)
    b, n, s, d = stacked.shape
    return stacked.permute(0, 2, 1, 3).reshape(b, s, n * d).to(
        dtype=dtype, device=device
    )
