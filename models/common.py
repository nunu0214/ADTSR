"""两套推理模型共享的 adapter 与 loop 工具。"""
from __future__ import annotations

import os

import torch


def peft_base(model):
    """穿过 PeftModel/LoraModel 外壳，返回真正的 transformer。"""
    while hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        model = model.base_model.model
    return model


def resolve_adapter_dir(lora_path: str, name: str) -> str:
    candidates = [
        os.path.join(lora_path, name, name),
        os.path.join(lora_path, name),
        lora_path,
    ]
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "adapter_config.json")):
            return candidate
    raise FileNotFoundError(
        f"Cannot find LoRA adapter '{name}' under {lora_path}. Tried: {candidates}"
    )


def try_resolve_adapter_dir(lora_path: str, name: str):
    try:
        return resolve_adapter_dir(lora_path, name)
    except FileNotFoundError:
        return None


def build_schedule(depth: int, num_loops: int, loop_start, loop_end) -> list[int]:
    """把 [loop_start, loop_end) 的共享 block 段展开 num_loops 次。"""
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}")
    if loop_start is None or num_loops == 1:
        return list(range(depth))
    start = int(loop_start)
    end = depth if loop_end in (0, None) else int(loop_end)
    if not 0 <= start < end <= depth:
        raise ValueError(
            f"need 0 <= loop_start < loop_end <= {depth}, got [{start}, {end})"
        )
    return (
        list(range(start))
        + list(range(start, end)) * num_loops
        + list(range(end, depth))
    )


def gate_profile(loops: int, mode: str, ratio: float, gate_max: float):
    if mode == "none":
        return [1.0] * loops
    if mode == "exp":
        return [min(float(ratio) ** r, float(gate_max)) for r in range(loops)]
    if mode == "learn":
        return None
    raise ValueError(f"未知 loop_gate_mode：{mode}")


def plan_loop(cfg, lora_path: str, depth: int, num_loops_override=None) -> dict:
    """根据 checkpoint 配置选择门控循环或与其等价的全 1 门控展开。"""
    configured = cfg.get("num_loops", 1) or 1
    loops = int(num_loops_override if num_loops_override is not None else configured)
    if loops < 1:
        raise ValueError(f"num_loops 必须 >= 1，实际 {loops}")
    raw_start, raw_end = cfg.get("loop_start"), cfg.get("loop_end")
    if loops > 1 and raw_start is None:
        raise ValueError("num_loops > 1 时必须在 cfg.yml 中提供 loop_start")
    start = int(raw_start or 0)
    end = depth if raw_end in (0, None) else int(raw_end)
    if loops > 1 and not 0 <= start < end <= depth:
        raise ValueError(f"要求 0 <= loop_start < loop_end <= {depth}，收到 [{start}, {end})")

    mode = str(cfg.get("loop_gate_mode", "exp"))
    ratio = float(cfg.get("loop_gate_ratio", 1.0))
    gate_max = float(cfg.get("loop_gate_max", 2.0))
    gates = gate_profile(loops, mode, ratio, gate_max)
    extra_path = os.path.join(lora_path, "loop_extra.pt")
    extra = None
    if os.path.isfile(extra_path):
        extra = torch.load(extra_path, map_location="cpu", weights_only=False)
        saved = extra.get("num_loops")
        if saved is not None and int(saved) != loops:
            raise ValueError(
                f"loop_extra.pt 的 num_loops={saved} 与当前值 {loops} 不一致"
            )

    gated_needed = loops > 1 and (
        gates is None or any(abs(float(g) - 1.0) > 1e-9 for g in gates)
    )
    impl = "gated" if gated_needed else "schedule"
    schedule = build_schedule(depth, loops, raw_start, raw_end)
    return {
        "impl": impl,
        "loops": loops,
        "start": start,
        "end": end,
        "mode": mode,
        "ratio": ratio,
        "gate_max": gate_max,
        "gates": gates,
        "extra": extra,
        "schedule": schedule,
    }


def load_learned_gamma(plan: dict, gate) -> None:
    if plan["mode"] != "learn":
        return
    gamma = (plan["extra"] or {}).get("gamma")
    if gamma is None or len(gamma) != plan["loops"]:
        raise ValueError("learn 模式需要 loop_extra.pt 中长度等于 num_loops 的 gamma")
    gate.gamma.data = gamma.detach().float().to(gate.gamma.device)
