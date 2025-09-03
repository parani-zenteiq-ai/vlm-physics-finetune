# run_train.py
import os
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description="Train VLM with QLoRA + projector tiny-LoRA")
    parser.add_argument("--gpus", type=int, choices=[2, 4], required=True, help="Number of GPUs to use (2 or 4)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--exp_name", type=str, default="qwen2vl_scienceqa", help="Output directory name")
    args = parser.parse_args()

    # Choose config file
    acc_config = f"configs/accelerate_config_{args.gpus}gpu.yaml"
    output_dir = f"outputs/{args.exp_name}"
    # Inside run_train.py
command = [
    "accelerate", "launch", "--config_file", acc_config,  # NO --deepspeed
    "train_vlm.py",
    "--model_name_or_path", "Qwen/Qwen2-VL-7B-Instruct",
    "--train_jsonl", "data/train.jsonl",
    "--val_jsonl", "data/val.jsonl",
    "--image_root", "data",
    "--output_dir", output_dir,
    "--num_train_epochs", "1",
    "--per_device_train_batch_size", "1",
    "--gradient_accumulation_steps", "8",
    "--llm_lora_r", "16",
    "--llm_lora_alpha", "32",
    "--llm_lora_dropout", "0.05",
    "--proj_lora_r", "8",
    "--proj_lora_alpha", "16",
    "--proj_lora_dropout", "0.05",
    "--logging_steps", "10",
    "--eval_steps", "100",
    "--save_steps", "100",
    "--bf16"
]




    if args.wandb:
        command.append("--use_wandb")

    print(" Launching training:")
    print(" ".join(command))

    subprocess.run(command)

if __name__ == "__main__":
    main()
