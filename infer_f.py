#!/usr/bin/env python
"""FLUX.3 文件夹 ×4 超分推理，只读取本地模型与图像。"""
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
from omegaconf import OmegaConf
from PIL import Image

from models.flux3 import ADTSR_FLUX3_Infer

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def parse_args():
    parser = argparse.ArgumentParser(
        description="对输入文件夹中的全部图片执行 FLUX.3 ×4 SR，输出为同名 PNG。"
    )
    parser.add_argument("--input_dir", required=True, help="低清图片文件夹")
    parser.add_argument("--output_dir", required=True, help="×4 结果保存文件夹")
    parser.add_argument("--flux3_path", required=True, help="本地 FLUX.3 底模目录")
    parser.add_argument("--lora_path", required=True, help="weight-N checkpoint 根目录")
    parser.add_argument("--config", default=None, help="默认读取 <lora_path>/cfg.yml")
    parser.add_argument("--device", default="cuda", help="例如 cuda、cuda:0 或 cuda:1")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--seed", type=int, default=2026, help="与文件名共同决定每图种子")
    parser.add_argument("--mid_timestep", type=int, default=None, help="默认使用 cfg.yml")
    parser.add_argument("--shift", type=float, default=None, help="默认使用 cfg.yml 的 flux3_shift")
    parser.add_argument("--prompt", default=None, help="默认使用 cfg.yml 的 fixed_prompt")
    parser.add_argument("--num_loops", type=int, default=None, help="默认使用 cfg.yml")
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


def prepare_x4(image: Image.Image, align: int = 32):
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


@torch.inference_mode()
def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用 CUDA，请检查 --device 和环境")
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    files = collect_images(input_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint, cfg = load_config(args)
    flux3_path = Path(args.flux3_path).expanduser().resolve()
    if not flux3_path.is_dir():
        raise FileNotFoundError(f"FLUX.3 底模目录不存在：{flux3_path}")

    model = ADTSR_FLUX3_Infer(
        flux3_path=str(flux3_path),
        lora_path=str(checkpoint),
        mid_timestep=args.mid_timestep,
        shift=args.shift,
        num_loops=args.num_loops,
        prompt=args.prompt,
        device=str(device),
        dtype=DTYPES[args.dtype],
        cfg=cfg,
    )
    model.eval().requires_grad_(False)
    print(f"共 {len(files)} 张图片；输出目录：{output_dir}")

    for index, path in enumerate(files, 1):
        dst = output_dir / f"{path.stem}.png"
        if args.skip_existing and dst.is_file():
            print(f"[{index}/{len(files)}] 跳过 {dst.name}")
            continue
        seed = (args.seed + zlib.crc32(path.name.encode("utf-8"))) % (2**31)
        torch.manual_seed(seed)
        with Image.open(path) as image:
            x, target_size = prepare_x4(image)
        x = x.to(device=device, dtype=DTYPES[args.dtype])
        pred = model(x)
        if not torch.isfinite(pred).all():
            raise FloatingPointError(f"{path.name} 的模型输出包含 NaN/Inf")
        width, height = target_size
        pred = pred[0, :, :height, :width].float().add_(1).mul_(0.5).clamp_(0, 1).cpu()
        output = TF.to_pil_image(pred)
        if output.size != target_size:
            raise RuntimeError(f"输出尺寸 {output.size} 不符合 ×4 目标 {target_size}")
        output.save(dst)
        print(f"[{index}/{len(files)}] {path.name} -> {dst.name} {width}x{height}")
        del x, pred, output
    print("推理完成")


if __name__ == "__main__":
    main()
