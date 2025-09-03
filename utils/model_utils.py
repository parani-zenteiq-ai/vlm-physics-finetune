# utils/model_utils.py (unchanged)
from typing import List, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Qwen2VLForConditionalGeneration

def load_processor(model_name: str):
    return AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

def load_4bit_model(model_name: str, torch_dtype=torch.bfloat16, device_map="auto"):
    qconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_dtype,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=qconfig,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    return model

def freeze_vision_encoder(model: nn.Module):
    """
    Freezes vision tower/encoder parameters (common names across Qwen2-VL/LLaVA families).
    """
    VISION_HINTS = ("vision_tower", "vision_model", "visual", "clip", "image_tower", "vit")
    for n, p in model.named_parameters():
        if any(h in n for h in VISION_HINTS):
            p.requires_grad = False

def resolve_llm_lora_targets(model: nn.Module) -> List[str]:
    """
    Reasonable default target leaf names for LLM blocks across many decoder-only archs.
    """
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def apply_llm_qlora(
    model: nn.Module,
    target_modules: List[str],
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
):
    """
    Injects LoRA into LLM blocks using PEFT (QLoRA).
    Model must already be loaded in 4-bit and prepared for k-bit training.
    """
    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_cfg)  # adapter name "default"
    model.print_trainable_parameters()
    return model

def prepare_for_kbit(model: nn.Module):
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model