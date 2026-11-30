#!/usr/bin/env python
"""Z-Image 文件夹 ×4 超分推理，只读取本地模型与图像。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import zlib

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import ZImagePipeline
from omegaconf import OmegaConf
from PIL import Image

from models.common import load_learned_gamma, peft_base, plan_loop
from models.z_loop import install_gated_core
from models.zimage import ADTSR_Z_Infer, make_generator

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def parse_args():
    parser = argparse.ArgumentParser(
        description="对输入文件夹中的全部图片执行 Z-Image ×4 SR，输出为同名 PNG。"
    )
    parser.add_argument("--input_dir", required=True, help="低清图片文件夹")
    parser.add_argument("--output_dir", required=True, help="×4 结果保存文件夹")
    parser.add_argument("--zimage_path", required=True, help="本地 Z-Image 底模目录")
    parser.add_argument("--lora_path", required=True, help="weight-N checkpoint 根目录")
    parser.add_argument("--config", default=None, help="默认读取 <lora_path>/cfg.yml")
    parser.add_argument("--device", default="cuda", help="例如 cuda、cuda:0 或 cuda:1")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--seed", type=int, default=2026, help="与文件名共同决定每图种子")
    parser.add_argument("--mid_timestep", type=int, default=None, help="默认使用 cfg.yml")
    parser.add_argument("--prompt", default=None, help="默认使用 cfg.yml 的 fixed_prompt")
    parser.add_argument("--num_loops", type=int, default=None, help="默认使用 cfg.yml")
    parser.add_argument(
        "--tile_size", type=int, default=None,
        help="DiT 分块对应的像素边长，默认取 cfg.yml 的 resolution",
    )
    parser.add_argument(
        "--tile_overlap", type=int, default=None,
        help="分块重叠像素，默认 tile_size 的一半",
    )
    parser.add_argument("--skip_existing", action="store_true", help="跳过已存在的输出 PNG")
    return parser.parse_args()


def load_config(args) -> tuple[Path, OmegaConf]:
    checkpoint = Path(args.lora_path).expanduser().resolve()
    config = Path(args.config).expanduser().resolve() if args.config else checkpoint / "cfg.yml"
    if not config.is_file() and args.config is None:
        config = checkpoint.parent / "cfg.yml"
    if not config.is_file():
        raise FileNotFoundError(f"找不到推理配置：{config}；可用 --config 指定")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"LoRA checkpoint 目录不存在：{checkpoint}")
    return checkpoint, OmegaConf.load(config)


def collect_images(input_dir: Path, output_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入目录不存在：{input_dir}")
    if input_dir == output_dir:
        raise ValueError("input_dir 与 output_dir 不能相同，以免覆盖原图")
    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"输入目录没有支持的图片：{input_dir}")
    names = [p.stem for p in files]
    if len(names) != len(set(names)):
        raise ValueError("不同扩展名的同名图片会生成同一个 PNG，请先重命名")
    return files


def prepare_x4(image: Image.Image, align: int):
    image = image.convert("RGB")
    width, height = image.size
    target_size = (width * 4, height * 4)
    x = TF.to_tensor(image).unsqueeze(0)
    x = F.interpolate(x, size=(target_size[1], target_size[0]),
                      mode="bicubic", align_corners=False)
    x = x.clamp(0, 1) * 2 - 1
    pad_h = (-x.shape[-2]) % align
    pad_w = (-x.shape[-1]) % align
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, target_size


def load_prompt(cfg, checkpoint: Path, prompt: str | None, device, dtype):
    cache = None if prompt is not None else cfg.get("fixed_prompt_path")
    if cache:
        path = Path(cache).expanduser()
        if not path.is_absolute():
            path = checkpoint / path
        value = torch.load(path, map_location="cpu", weights_only=True)
        embeds = value["prompt_embeds"]
    else:
        text = prompt if prompt is not None else (cfg.get("fixed_prompt") or "")
        pipe = ZImagePipeline.from_pretrained(
            str(cfg.zimage_path), transformer=None, vae=None,
            torch_dtype=dtype, local_files_only=True,
        ).to(device)
        with torch.no_grad():
            embeds, _ = pipe.encode_prompt(
                text, device=device, do_classifier_free_guidance=False,
            )
        embeds = [e.detach().cpu() for e in embeds]
        pipe.to("cpu")
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not isinstance(embeds, (list, tuple)) or len(embeds) != 1 or embeds[0].ndim != 2:
        raise ValueError("固定 prompt 必须是包含单条二维 embedding 的列表")
    return [embeds[0].to(device=device, dtype=dtype)]


def configure_loop(model, cfg, checkpoint: Path, num_loops_override):
    base = peft_base(model.transformer)
    plan = plan_loop(cfg, str(checkpoint), len(list(base.layers)), num_loops_override)
    if plan["impl"] == "gated":
        gate = install_gated_core(
            base, plan["start"], plan["end"], plan["loops"],
            plan["mode"], plan["ratio"], plan["gate_max"],
        )
        load_learned_gamma(plan, gate)
        print(f"Gated loop [{plan['start']}, {plan['end']}) "
              f"x{plan['loops']}: {gate.gate_values()}")
    else:
        canonical = list(base.layers)
        base._loop_base_layers = canonical
        base.layers = torch.nn.ModuleList([canonical[i] for i in plan["schedule"]])
        if plan["loops"] > 1:
            print(f"Schedule loop [{plan['start']}, {plan['end']}) "
                  f"x{plan['loops']} -> {len(plan['schedule'])} passes")
    model.transformer = base
    model.eval().requires_grad_(False)


@torch.inference_mode()
def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用 CUDA，请检查 --device 和环境")
    dtype = DTYPES[args.dtype]
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    files = collect_images(input_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint, cfg = load_config(args)
    cfg.zimage_path = str(Path(args.zimage_path).expanduser().resolve())
    if not Path(cfg.zimage_path).is_dir():
        raise FileNotFoundError(f"Z-Image 底模目录不存在：{cfg.zimage_path}")

    tile_size = int(args.tile_size or cfg.get("resolution", 1024))
    tile_overlap = int(args.tile_overlap if args.tile_overlap is not None else tile_size // 2)
    if tile_size < 16 or tile_size % 16:
        raise ValueError("tile_size 必须是 >=16 且为 16 的倍数")
    if tile_overlap < 0 or tile_overlap >= tile_size or tile_overlap % 8:
        raise ValueError("tile_overlap 必须为 8 的倍数，且满足 0 <= overlap < tile_size")
    mid_timestep = int(
        args.mid_timestep if args.mid_timestep is not None else cfg.get("mid_timestep", 750)
    )
    model = ADTSR_Z_Infer(
        zimage_path=str(cfg.zimage_path), lora_path=str(checkpoint), device=device,
        weight_dtype=dtype, mid_timestep=mid_timestep,
        process_size=tile_size, enable_vae_tiling=False,
    )
    configure_loop(model, cfg, checkpoint, args.num_loops)
    prompt = load_prompt(cfg, checkpoint, args.prompt, device, dtype)
    latent_tile = tile_size // model.vae_scale_factor
    latent_overlap = tile_overlap // model.vae_scale_factor
    model.vae.enable_slicing()
    print(f"共 {len(files)} 张图片；输出目录：{output_dir}")

    for index, path in enumerate(files, 1):
        dst = output_dir / f"{path.stem}.png"
        if args.skip_existing and dst.is_file():
            print(f"[{index}/{len(files)}] 跳过 {dst.name}")
            continue
        with Image.open(path) as image:
            x, target_size = prepare_x4(image, model.vae_scale_factor * 2)
        latent_h = x.shape[-2] // model.vae_scale_factor
        latent_w = x.shape[-1] // model.vae_scale_factor
        full = latent_h * latent_w <= latent_tile * latent_tile
        if full:
            model.vae.disable_tiling()
        else:
            model.vae.enable_tiling()
        x = x.to(device=device, dtype=dtype)
        seed = (args.seed + zlib.crc32(path.name.encode("utf-8"))) % (2**31)
        pred, elapsed = model(
            x, prompt, latent_tile, latent_overlap,
            generator=make_generator(device, seed), disable_latent_tiling=full,
            tile_blend="gaussian",
        )
        if not torch.isfinite(pred).all():
            raise FloatingPointError(f"{path.name} 的模型输出包含 NaN/Inf")
        width, height = target_size
        pred = pred[0, :, :height, :width].float().add_(1).mul_(0.5).clamp_(0, 1).cpu()
        output = TF.to_pil_image(pred)
        if output.size != target_size:
            raise RuntimeError(f"输出尺寸 {output.size} 不符合 ×4 目标 {target_size}")
        output.save(dst)
        mode = "full" if full else "tiled"
        print(f"[{index}/{len(files)}] {path.name} -> {dst.name} "
              f"{width}x{height} ({mode}, {elapsed:.2f}s)")
        del x, pred, output
    print("推理完成")


if __name__ == "__main__":
    main()
