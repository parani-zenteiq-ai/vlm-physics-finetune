# utils/lora_projector.py (unchanged)
from typing import List, Tuple
import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model

def add_lora_to_projector(
    model: nn.Module,
    projector_keywords: List[str],
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05
) -> Tuple[int, List[str]]:
    """
    Manually wraps Linear layers in projector modules with LoRA (non-PEFT, simple implementation).
    Returns number wrapped and their paths.
    """
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=[".*"]  # All linears in matched modules
    )
    wrapped_count = 0
    wrapped_paths = []
    for name, module in model.named_modules():
        if any(k in name for k in projector_keywords) and isinstance(module, nn.Linear):
            inject_adapter_in_model(lora_cfg, module, adapter_name="projector_lora")
            wrapped_paths.append(name)
            wrapped_count += 1
    return wrapped_count, wrapped_paths

def collect_projector_lora_params(model: nn.Module) -> List[Tuple[str, torch.Tensor]]:
    """
    Collects LoRA A/B params from projector adapters.
    """
    params = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "projector_lora" in getattr(module, "active_adapters", []):
            params.append((f"{name}.lora_A", module.lora_A))
            params.append((f"{name}.lora_B", module.lora_B))
    return params