# ADTSR: Activating Intermediate Layers in Diffusion Transformers for One-Step Real-World Image Super-Resolution

<p align="center">
  <img src="assets/ADTSR.png" alt="ADTSR logo" width="70%">
</p>

## 👀Results

![ADTSR results](assets/results.jpg)

## 🔧 Environment

```bash
conda create -n adtsr python=3.12 -y
conda activate adtsr
pip install -r requirements.txt
```

## 🚀 Quick Inference

### 1. Download the base models

Install the Hugging Face CLI, then download the [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) and [FLUX.3 Image Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) model repositories. FLUX.3 is gated: accept its access terms on the model page and run `hf auth login` before downloading it.

```bash
pip install -U huggingface_hub
hf download Tongyi-MAI/Z-Image --local-dir ./checkpoints/Z-Image
hf auth login
hf download black-forest-labs/flux-3-image-klein-base --local-dir ./checkpoints/flux-3-image-klein-base
```

Keep each downloaded model's directory structure intact. Pass the Z-Image directory to `--zimage_path` and the FLUX.3 directory to `--flux3_path`.

### 2. Download the ADTSR LoRA checkpoints

Download the [ADTSR weights](https://huggingface.co/Nunuvv/ADTSR):

```bash
hf download Nunuvv/ADTSR --local-dir ./checkpoints/ADTSR
```

For each model, set `--lora_path` to its matching checkpoint directory (the `weight-N` directory containing `zimage_adapter` or `flux3_adapter`). The inference scripts load `cfg.yml` from that directory or its parent; use `--config /path/to/cfg.yml` if it is stored elsewhere.

### 3. Run inference

Put the low-resolution images in `./inputs`. Run the command for the model whose base weights and ADTSR checkpoint you downloaded. Results are saved as ×4 PNGs in the chosen output directory.

```bash
# Z-Image
python infer_z.py --input_dir ./inputs --output_dir ./outputs/zimage --zimage_path ./checkpoints/Z-Image --lora_path /path/to/zimage/weight-N

# FLUX.3 Image Klein Base
python infer_f.py --input_dir ./inputs --output_dir ./outputs/flux3 --flux3_path ./checkpoints/flux-3-image-klein-base --lora_path /path/to/flux3/weight-N
```

## 🤗 Training[TODO]
