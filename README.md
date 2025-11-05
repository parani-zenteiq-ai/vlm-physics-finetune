# VLM Physics Fine-tuning with QLoRA

Fine-tune Qwen2-VL-7B-Instruct for science question answering using efficient QLoRA + projector LoRA.

## Features

- 🚀 Memory-efficient training with 4-bit quantization
- 🎯 Dual LoRA: LLM QLoRA + Projector tiny-LoRA
- 🔥 Multi-GPU support (2 or 4 GPUs)
- 📊 ScienceQA dataset with automatic preparation

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
python dataset/prepare_scienceqa.py
```

Creates `data/train.jsonl`, `data/val.jsonl`, and downloads images to `data/images/`.

### 3. Train

**Simple (recommended):**
```bash
    python train_vlm.py --model_name_or_path Qwen/Qwen2-VL-7B-Instruct --train_jsonl data/train.jsonl --val_jsonl data/val.jsonl --image_root data --output_dir outputs/exp --use_wandbB
```
### 4. Inference

```bash
python inference_finetuned.py \
  --base_model_path Qwen/Qwen2-VL-7B-Instruct \
  --adapter_path outputs/my_experiment \
  --image_path test_image.jpg \
  --question "What is shown in this image?"
```


## References

- [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [ScienceQA Dataset](https://huggingface.co/datasets/derek-thomas/ScienceQA)