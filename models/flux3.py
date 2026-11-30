"""FLUX.3 ×4 SR 推理模型，包含 LoRA、Qwen3-VL 和 loop 加载。"""
import os

import torch
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux3Transformer2DModel,
)
from omegaconf import OmegaConf
from peft import PeftModel

from models.common import (
    load_learned_gamma,
    plan_loop,
    resolve_adapter_dir,
    try_resolve_adapter_dir,
)
from models.flux3_loop import install_gated_core
from models.flux3_utils import (
    FLOW_SHIFT,
    decode_latents,
    encode_images,
    get_qwen3vl_prompt_embeds,
    pack_latents,
    prepare_latent_ids,
    prepare_text_ids,
    unpack_latents,
)


class ADTSR_FLUX3_Infer(torch.nn.Module):
    def __init__(
        self,
        flux3_path: str,
        lora_path: str,
        mid_timestep: int = None,
        shift: float = None,
        num_loops: int = None,
        prompt: str = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        prompt_cache: str = None,
        cfg=None,
        text_out_layers=None,
        max_sequence_length=None,
        pad_to=None,
    ):
        super().__init__()
        if cfg is None:
            cfg = {}
            cfg_path = os.path.join(lora_path, "cfg.yml")
            if os.path.isfile(cfg_path):
                cfg = OmegaConf.load(cfg_path)
        self.device = device
        self.dtype = dtype
        mid_timestep = int(
            mid_timestep if mid_timestep is not None else cfg.get("mid_timestep", 791)
        )
        shift = float(shift if shift is not None else cfg.get("flux3_shift", FLOW_SHIFT))
        prompt = prompt if prompt is not None else cfg.get("fixed_prompt", "")

        # ---- VAE（fp32，训练侧同一套归一化） ----
        vae = AutoencoderKLFlux2.from_pretrained(
            os.path.join(flux3_path, "vae"), torch_dtype=torch.float32
        )
        vae.requires_grad_(False).eval()
        vae_adapter = try_resolve_adapter_dir(lora_path, "vae_encoder_adapter")
        if vae_adapter is not None:
            print(f"Loading VAE encoder LoRA from {vae_adapter}")
            vae.encoder = PeftModel.from_pretrained(vae.encoder, vae_adapter, is_trainable=False)
            vae.encoder.merge_and_unload()
        self.vae = vae.to(device).eval()

        # ---- transformer + LoRA ----
        transformer = Flux3Transformer2DModel.from_pretrained(
            os.path.join(flux3_path, "transformer"), torch_dtype=dtype
        )
        dit_adapter = resolve_adapter_dir(lora_path, "flux3_adapter")
        print(f"Loading FLUX.3 LoRA from {dit_adapter}")
        transformer = PeftModel.from_pretrained(transformer, dit_adapter, is_trainable=False)
        transformer = transformer.merge_and_unload()
        transformer.requires_grad_(False).eval()

        # ---- loop：非 1 门控必须走 GatedCoreLoopFlux3，不能用展开近似 ----
        blocks = list(transformer.single_transformer_blocks)
        plan = plan_loop(cfg, lora_path, len(blocks), num_loops)
        self.num_loops = plan["loops"]
        self.loop_plan = plan
        if plan["impl"] == "gated":
            gate = install_gated_core(
                transformer,
                plan["start"],
                plan["end"],
                plan["loops"],
                plan["mode"],
                plan["ratio"],
                plan["gate_max"],
            )
            load_learned_gamma(plan, gate)
            print(
                f"Gated loop [{plan['start']}, {plan['end']}) x{plan['loops']}: "
                f"{gate.gate_values()}"
            )
        elif plan["loops"] > 1:
            transformer.single_transformer_blocks = torch.nn.ModuleList(
                [blocks[i] for i in plan["schedule"]]
            )
            print(
                f"Schedule loop [{plan['start']}, {plan['end']}) "
                f"x{plan['loops']} -> {len(plan['schedule'])} passes"
            )
        self.transformer = transformer.to(device).eval()

        # ---- flow 时间步（静态 shift，与训练一致） ----

        scheduler = FlowMatchEulerDiscreteScheduler(shift=shift, use_dynamic_shifting=False)
        scheduler.set_timesteps(1000, device=device)
        self.sigma_t = float(scheduler.sigmas[mid_timestep].item())
        print(
            f"OMGSR-FLUX3 mid-timestep index={mid_timestep}, sigma={self.sigma_t:.6f}, "
            f"shift={shift}, loops={self.num_loops}"
        )

        # ---- prompt embeds（Qwen3-VL 用后即卸） ----
        if prompt_cache and os.path.isfile(prompt_cache):
            cached = torch.load(prompt_cache, weights_only=False, map_location=device)
            self.prompt_embeds = cached["prompt_embeds"].to(device=device, dtype=dtype)
            self.txt_ids = cached["txt_ids"].to(device)
        else:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            processor = AutoProcessor.from_pretrained(
                os.path.join(flux3_path, "text_encoder"), local_files_only=True
            )
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                os.path.join(flux3_path, "text_encoder"),
                torch_dtype=dtype,
                local_files_only=True,
            ).to(device)
            self.prompt_embeds = get_qwen3vl_prompt_embeds(
                text_encoder,
                processor,
                prompt,
                device,
                dtype,
                text_out_layers=text_out_layers or cfg.get("flux3_text_out_layers"),
                max_sequence_length=(
                    max_sequence_length or cfg.get("flux3_max_sequence_length")
                ),
                pad_to=pad_to or cfg.get("flux3_text_pad_to"),
            )
            self.txt_ids = prepare_text_ids(self.prompt_embeds.shape[1], device)
            del text_encoder, processor
            torch.cuda.empty_cache()
            if prompt_cache:
                torch.save(
                    {"prompt_embeds": self.prompt_embeds.cpu(), "txt_ids": self.txt_ids.cpu()},
                    prompt_cache,
                )
                print(f"prompt cache saved -> {prompt_cache}")
        print(f"prompt tokens: {self.prompt_embeds.shape[1]}")

    @torch.no_grad()
    def forward(self, lq: torch.Tensor) -> torch.Tensor:
        """LQ [-1,1] BCHW -> SR [-1,1] BCHW（整图一次，不做 tile）。"""
        h, w = lq.shape[-2] // 16, lq.shape[-1] // 16
        latent = encode_images(lq.float(), self.vae)
        packed = pack_latents(latent).to(dtype=self.dtype)
        bsz = packed.shape[0]
        pe = self.prompt_embeds.expand(bsz, -1, -1)

        velocity = self.transformer(
            hidden_states=packed,
            encoder_hidden_states=pe,
            timestep=torch.full((bsz,), self.sigma_t, device=lq.device, dtype=self.dtype),
            img_ids=prepare_latent_ids(h, w, lq.device),
            txt_ids=self.txt_ids,
            return_dict=False,
        )[0]
        x0 = packed.float() - self.sigma_t * velocity.float()
        return decode_latents(unpack_latents(x0, h, w), self.vae)
