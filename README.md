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

[Download LoRA weights](https://huggingface.co/Nunuvv/ADTSR)

```bash
python infer_z.py --input_dir /path/to/inputs --output_dir /path/to/outputs --zimage_path /path/to/zimage --lora_path /path/to/zimage_checkpoint
python infer_f.py --input_dir /path/to/inputs --output_dir /path/to/outputs --flux3_path /path/to/flux3 --lora_path /path/to/flux3_checkpoint
```

## 🤗 Training[TODO]
