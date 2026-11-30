# ADTSR: Activating Intermediate Layers in Diffusion Transformers for One-Step Real-World Image Super-Resolution

![ADTSR logo](assets/ADTSR.png)

This repository contains **4× image super-resolution inference code** for two local base models: **Z-Image** and **FLUX.3**. Each entry point processes the images in one input directory and writes same-name PNG files to an output directory.

## Contents

| File | Purpose |
| --- | --- |
| `infer_z.py` | Z-Image inference, with latent tiling for larger images |
| `infer_f.py` | FLUX.3 inference on the full image |
| `models/` | Model wrappers, LoRA loading, loop logic, and inference utilities |
| `assets/` | Images used in this README |
| `requirements.txt` | Python dependencies |

Base-model files, trained LoRA checkpoints, input images, and generated results must be supplied locally.

## Requirements

- Python 3.10 or newer
- A CUDA-capable GPU with sufficient memory for the chosen base model and image size
- A local copy of the corresponding Z-Image or FLUX.3 base model
- A compatible trained ADTSR LoRA checkpoint and its `cfg.yml`

Install the pinned Python dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts set Hugging Face and Transformers to offline mode. Model files must already be present on disk; inference does not download them.

## Checkpoint layout

Pass the checkpoint directory with `--lora_path`. It must contain the model-specific adapter (`zimage_adapter` or `flux3_adapter`) and normally a `cfg.yml`. A VAE encoder adapter is optional. The loader accepts an adapter either directly in its named directory or one level below it.

```text
weight-N/
├── cfg.yml
├── zimage_adapter/          # for Z-Image; contains adapter_config.json
├── flux3_adapter/           # for FLUX.3; contains adapter_config.json
├── vae_encoder_adapter/     # optional
└── loop_extra.pt            # needed for learned loop gates
```

Only the adapter for the selected base model is required. If `cfg.yml` is not inside `--lora_path`, the scripts also look in its parent directory; use `--config /path/to/cfg.yml` to specify another location. Keep the configuration values used with the trained checkpoint, especially the timestep, prompt, and loop settings. When `num_loops > 1`, `loop_start` is required. `loop_gate_mode: learn` also requires compatible `gamma` values in `loop_extra.pt`.

## Run inference

Put the low-resolution images in one directory. Supported input formats are PNG, JPEG, BMP, TIFF, and WebP. The scripts read files in that directory only, not its subdirectories. Use a separate output directory; every result is a PNG at exactly **4× the input width and height**. Input files with the same stem, such as `photo.jpg` and `photo.png`, cannot be processed together because they would produce the same output filename.

### Z-Image

`--zimage_path` points to a complete local Z-Image pipeline, including its `vae`, `transformer`, and `scheduler` components and the files needed to encode the prompt.

```bash
python infer_z.py \
  --input_dir /path/to/low_res_images \
  --output_dir /path/to/results_z \
  --zimage_path /path/to/zimage_base \
  --lora_path /path/to/zimage_checkpoint
```

For large images, Z-Image switches to latent tiling automatically. `--tile_size` sets the tile edge in output pixels (a multiple of 16); `--tile_overlap` sets the overlap (a multiple of 8). By default, the tile size comes from `resolution` in `cfg.yml`, or 1024 if it is absent, and overlap is half the tile size.

### FLUX.3

`--flux3_path` points to a local FLUX.3 directory containing `vae`, `transformer`, and `text_encoder`. FLUX.3 processes the full image without tiling, so memory use rises with image size.

```bash
python infer_f.py \
  --input_dir /path/to/low_res_images \
  --output_dir /path/to/results_f \
  --flux3_path /path/to/flux3_base \
  --lora_path /path/to/flux3_checkpoint
```

Both entry points accept `--device` (default `cuda`), `--dtype` (`bf16`, `fp16`, or `fp32`; default `bf16`), `--seed`, `--mid_timestep`, `--prompt`, `--num_loops`, `--config`, and `--skip_existing`. FLUX.3 additionally accepts `--shift`; Z-Image additionally accepts the tile options above. Run `python infer_z.py --help` or `python infer_f.py --help` for the full argument list.

The default seed is combined with each input filename, making repeated runs with the same checkpoint, configuration, and input names reproducible subject to the underlying GPU operations.
