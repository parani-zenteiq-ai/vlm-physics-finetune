# train_vlm.py (fixed)
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os
import json
import math
import argparse
from typing import List
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    set_seed,
)
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor

from data_utils import PhysicsVLMJsonlDataset, VLMDataCollator
from utils.model_utils import (
    load_processor, load_4bit_model, prepare_for_kbit, freeze_vision_encoder,
    resolve_llm_lora_targets, apply_llm_qlora
)
from utils.lora_projector import add_lora_to_projector, collect_projector_lora_params
from transformers import TrainingArguments


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a VLM for physics (thermal) with QLoRA + tiny projector LoRA")
    p.add_argument("--model_name_or_path", type=str, required=True, help="e.g., Qwen/Qwen2-VL-7B-Instruct")
    p.add_argument("--train_jsonl", type=str, required=True)
    p.add_argument("--val_jsonl", type=str, required=True)
    p.add_argument("--image_root", type=str, default=None, help="Optional root to prefix image paths")

    p.add_argument("--output_dir", type=str, default="outputs/exp")
    p.add_argument("--num_train_epochs", type=int, default=5)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--save_steps", type=int, default=400)
    p.add_argument("--save_total_limit", type=int, default=2)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--tf32", action="store_true", default=True)

    # LLM QLoRA
    p.add_argument("--llm_lora_r", type=int, default=64)
    p.add_argument("--llm_lora_alpha", type=int, default=128)
    p.add_argument("--llm_lora_dropout", type=float, default=0.05)
    p.add_argument("--llm_target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    # Projector tiny-LoRA
    p.add_argument("--proj_lora_r", type=int, default=32)
    p.add_argument("--proj_lora_alpha", type=int, default=64)
    p.add_argument("--proj_lora_dropout", type=float, default=0.05)
    p.add_argument("--projector_keywords", type=str, default="mm_projector")

    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="vlm-physics")
    return p.parse_args()

def main():
    args = parse_args()
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    set_seed(args.seed)

    # 1) Processor & Model
    processor = load_processor(args.model_name_or_path)
    #model = load_4bit_model(args.model_name_or_path, torch_dtype=torch.bfloat16, device_map="auto")
    # device_id = torch.cuda.current_device()
    # model = load_4bit_model(
    #     args.model_name_or_path,
    #     torch_dtype=torch.bfloat16,
    #     device_map={"": device_id},
    # )
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-7B-Instruct", torch_dtype="auto", device_map="auto"
    )

    model = prepare_for_kbit(model)
    freeze_vision_encoder(model)

    # 2) Tiny-LoRA on projector (wrap projector linear layers only)
    projector_keywords = [k.strip() for k in args.projector_keywords.split(",") if k.strip()]
    n_wrapped, wrapped_paths = add_lora_to_projector(
        model,
        projector_keywords=projector_keywords,
        r=args.proj_lora_r,
        lora_alpha=args.proj_lora_alpha,
        lora_dropout=args.proj_lora_dropout
    )
    if n_wrapped == 0:
        print("[WARN] No projector Linear layers matched. "
              "You can override --projector_keywords, or your model may expose a different name.")
    else:
        print(f"[INFO] Tiny-LoRA wrapped {n_wrapped} projector Linear layers:")
        for p in wrapped_paths[:10]:
            print(f"  - {p}")
        if n_wrapped > 10:
            print(f"  ... (+{n_wrapped-10} more)")

    # 3) QLoRA on LLM blocks via PEFT
    llm_targets = [t.strip() for t in args.llm_target_modules.split(",") if t.strip()]
    
    model = apply_llm_qlora(
        model,
        target_modules=llm_targets,
        r=args.llm_lora_r,
        alpha=args.llm_lora_alpha,
        dropout=args.llm_lora_dropout
    )

    # 4) Datasets & Collator
    # Create datasets without filtering first
    train_ds = PhysicsVLMJsonlDataset(args.train_jsonl, image_root=args.image_root, processor=processor)
    val_ds = PhysicsVLMJsonlDataset(args.val_jsonl, image_root=args.image_root, processor=processor)
    
    # The filtering is already done in the dataset constructor, so no need to filter again
    # If you still want additional filtering, you can add a method to the dataset class
    
    collator = VLMDataCollator(processor=processor, max_seq_len=args.max_seq_len)

    # 5) Training args
    report_to = ["wandb"] if args.use_wandb else []
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        report_to=report_to,
        ddp_find_unused_parameters=False,
    )

    # 6) Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=processor.tokenizer,  # for logging/metrics shapes
    )

    # 7) Train
    trainer.train()

    # 8) Save adapters:
    #    - PEFT LLM LoRA adapter (via Trainer.save_model)
    #    - Projector LoRA A/B weights
    trainer.save_model(args.output_dir)
    proj_lora_path = os.path.join(args.output_dir, "projector_lora.pt")
    proj_lora_config_path = os.path.join(args.output_dir, "projector_lora_config.json")

    proj_state = {}
    for name, tensor in collect_projector_lora_params(model):
        proj_state[name] = tensor.detach().cpu()
    torch.save(proj_state, proj_lora_path)
    with open(proj_lora_config_path, "w") as f:
        json.dump({
            "r": args.proj_lora_r,
            "lora_alpha": args.proj_lora_alpha,
            "lora_dropout": args.proj_lora_dropout,
            "projector_keywords": projector_keywords
        }, f, indent=2)

    print(f"[OK] Saved LLM LoRA adapter + projector LoRA to: {args.output_dir}")

if __name__ == "__main__":
    main()