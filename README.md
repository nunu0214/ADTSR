# ADTSR: Activating Intermediate Layers in Diffusion Transformers for One-Step Real-World Image Super-Resolution

## 👀Results

![ADTSR results](assets/results.jpg)

## 🔧 Environment

```bash
python -m pip install -r requirements.txt
```

## 🚀 Quick Inference

```bash
python infer_z.py --input_dir /path/to/inputs --output_dir /path/to/outputs --zimage_path /path/to/zimage --lora_path /path/to/zimage_checkpoint
python infer_f.py --input_dir /path/to/inputs --output_dir /path/to/outputs --flux3_path /path/to/flux3 --lora_path /path/to/flux3_checkpoint
```

## 🤗 Training[TODO]
