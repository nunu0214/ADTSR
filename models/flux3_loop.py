from __future__ import annotations

import math
from typing import List, Sequence

import torch


def _gate_profile(num_loops: int, ratio: float, gate_max: float) -> List[float]:
    return [min(float(ratio) ** r, float(gate_max)) for r in range(num_loops)]


def _blocks_device(blocks: Sequence[torch.nn.Module]) -> torch.device:
    """从 blocks 的第一个参数推断设备；无参数时退化为 CPU。"""
    for blk in blocks:
        for p in blk.parameters():
            return p.device
    return torch.device("cpu")


class GatedCoreLoopFlux3(torch.nn.Module):

    def __init__(self, blocks, num_loops: int, mode: str = "learn",
                 ratio: float = 0.8, gate_max: float = 2.0):
        super().__init__()
        # 共享权重：直接持有原 block 的引用，不复制参数
        self.blocks = torch.nn.ModuleList(blocks)
        self.num_loops = int(num_loops)
        self.mode = str(mode)
        self.ratio = float(ratio)
        self.gate_max = float(gate_max)
        self.round_states: List[torch.Tensor] = []

        profile = _gate_profile(self.num_loops, self.ratio, self.gate_max)
        if self.mode == "learn":
            # 2*sigmoid(gamma)=v  =>  gamma = log(v / (2 - v))，v 夹在 (0,2) 内
            init = [math.log(v / (2.0 - v))
                    for v in (min(max(v, 1e-3), 2.0 - 1e-3) for v in profile)]
            self.gamma = torch.nn.Parameter(
                torch.tensor(init, dtype=torch.float32, device=_blocks_device(self.blocks))
            )
        elif self.mode in ("exp", "none"):
            buf = torch.ones(self.num_loops) if self.mode == "none" \
                else torch.tensor(profile, dtype=torch.float32)
            self.register_buffer("gate_buf", buf)
        else:
            raise ValueError(f"unknown loop_gate_mode: {self.mode}")

        if self.mode == "learn":
            self._exact_one = [False] * self.num_loops
        else:
            vals = profile if self.mode == "exp" else [1.0] * self.num_loops
            self._exact_one = [abs(float(v) - 1.0) <= 1e-12 for v in vals]

    def set_device(self, device) -> None:
        """gamma / gate_buf 跟随主干迁移（兼容外部直接 module.to(device)）。"""
        dev = torch.device(device)
        if self.mode == "learn":
            if self.gamma.device != dev:
                self.gamma.data = self.gamma.data.to(dev)
        else:
            if self.gate_buf.device != dev:
                self.gate_buf = self.gate_buf.to(dev)

    def gates(self) -> torch.Tensor:
        if self.mode == "learn":
            return 2.0 * torch.sigmoid(self.gamma)
        return self.gate_buf

    def gate_values(self) -> List[float]:
        with torch.no_grad():
            return [float(g) for g in self.gates()]

    def forward(self, hidden_states, encoder_hidden_states, temb_mod,
                temb_mod_context, image_rotary_emb):
        gates = self.gates()
        states: List[torch.Tensor] = []
        h, e = hidden_states, encoder_hidden_states
        for r in range(self.num_loops):
            out_h, out_e = h, e
            for blk in self.blocks:
                out_e, out_h = blk(
                    hidden_states=out_h,
                    encoder_hidden_states=out_e,
                    temb_mod=temb_mod,
                    temb_mod_context=temb_mod_context,
                    image_rotary_emb=image_rotary_emb,
                )
            g = gates[r]
            # g 静态等于 1 时直接取 out，避免 h + (out - h) 的舍入损失（见 __init__）
            h = out_h if self._exact_one[r] else h + g * (out_h - h)
            e = out_e                      # 文本流不门控（见模块 docstring）
            states.append(h)
        self.round_states = states
        return e, h


def install_gated_core(base, loop_start: int, loop_end: int, num_loops: int,
                       mode: str, ratio: float, gate_max: float) -> GatedCoreLoopFlux3:
    """把 base.single_transformer_blocks 的 [loop_start, loop_end) 段换成复合模块。"""
    canon = list(getattr(base, "_loop_base_blocks", None)
                 or base.single_transformer_blocks)
    if loop_end > len(canon) or loop_start >= loop_end:
        raise ValueError(
            f"loop range 非法: [{loop_start}, {loop_end})，模型只有 {len(canon)} 个 "
            f"single_transformer_blocks")
    base._loop_base_blocks = canon
    gate = GatedCoreLoopFlux3(canon[loop_start:loop_end], num_loops, mode, ratio, gate_max)
    base.single_transformer_blocks = torch.nn.ModuleList(
        canon[:loop_start] + [gate] + canon[loop_end:]
    )
    return gate
