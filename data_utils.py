# data_utils.py (fixed)
import json
from typing import List, Dict, Any
from datasets import load_dataset, Dataset
from PIL import Image
from transformers.data.data_collator import DataCollatorForLanguageModeling
import torch
import os

from datasets import load_dataset
import os
from transformers import AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info

class PhysicsVLMJsonlDataset:
    def __init__(self, jsonl_path: str, image_root: str = None, processor=None):
        if not os.path.exists(jsonl_path):
            raise ValueError(f"JSONL file not found: {jsonl_path}")
        
        # Load the raw dataset
        raw_dataset = load_dataset("json", data_files=jsonl_path, split="train")
        print(f"Loaded raw dataset with {len(raw_dataset)} samples from {jsonl_path}")
        
        self.image_root = image_root if image_root else os.path.dirname(jsonl_path)
        print(f"Using image root: {self.image_root}")
        
        if not os.path.isdir(self.image_root):
            print(f"WARNING: Image root directory not found: {self.image_root}")
            print("Available directories:", [d for d in os.listdir('.') if os.path.isdir(d)])
        
        self.processor = processor or AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
        
        # Debug: Print first few samples to understand data structure
        print("\n=== DEBUGGING FIRST 3 SAMPLES ===")
        for i in range(min(3, len(raw_dataset))):
            sample = raw_dataset[i]
            print(f"Sample {i}:")
            print(f"  Keys: {list(sample.keys())}")
            print(f"  Sample: {sample}")
            
            # Check image path construction
            if 'image' in sample:
                image_path = os.path.join(self.image_root, sample['image'].lstrip('images/'))
                print(f"  Constructed image path: {image_path}")
                print(f"  Image exists: {os.path.exists(image_path)}")
                
                # Try alternative path constructions
                alt_path1 = os.path.join(self.image_root, sample['image'])
                alt_path2 = os.path.join(self.image_root, 'images', sample['image'].lstrip('images/'))
                print(f"  Alternative path 1: {alt_path1} (exists: {os.path.exists(alt_path1)})")
                print(f"  Alternative path 2: {alt_path2} (exists: {os.path.exists(alt_path2)})")
        print("=== END DEBUG ===\n")
        
        # Create a simple validation function first
        def is_valid_sample(sample):
            """Validate sample with minimal requirements"""
            return True  # Start with no filtering to see all data
        
        # First, let's see what we have without any filtering
        print(f"\n🔍 VALIDATION CHECK:")
        test_samples = []
        for i in range(min(5, len(raw_dataset))):
            sample = raw_dataset[i]
            print(f"\nSample {i}: {sample}")
            
            # Normalize field names
            normalized_sample = dict(sample)
            
            # Handle different field name variations
            if 'image_path' in sample and 'image' not in sample:
                normalized_sample['image'] = sample['image_path']
            if 'prompt' in sample and 'question' not in sample:
                normalized_sample['question'] = sample['prompt']
            if 'text' in sample and 'question' not in sample:
                normalized_sample['question'] = sample['text']
            if 'response' in sample and 'answer' not in sample:
                normalized_sample['answer'] = sample['response']
            if 'output' in sample and 'answer' not in sample:
                normalized_sample['answer'] = sample['output']
            
            # Check required fields exist
            has_image = 'image' in normalized_sample and normalized_sample['image']
            has_question = 'question' in normalized_sample and normalized_sample['question']
            has_answer = 'answer' in normalized_sample and normalized_sample['answer']
            
            print(f"  Has image: {has_image}")
            print(f"  Has question: {has_question}")
            print(f"  Has answer: {has_answer}")
            
            if has_image:
                # Try different image path constructions
                image_candidates = [
                    os.path.join(self.image_root, normalized_sample['image']),
                    os.path.join(self.image_root, normalized_sample['image'].lstrip('images/')),
                    os.path.join(self.image_root, 'images', normalized_sample['image']),
                    os.path.join(self.image_root, 'images', normalized_sample['image'].lstrip('images/')),
                    normalized_sample['image'] if os.path.isabs(normalized_sample['image']) else None
                ]
                
                found_image = False
                for candidate in image_candidates:
                    if candidate and os.path.exists(candidate):
                        print(f"  ✅ Image found at: {candidate}")
                        found_image = True
                        break
                
                if not found_image:
                    print(f"  ❌ Image not found. Tried:")
                    for candidate in image_candidates:
                        if candidate:
                            print(f"    - {candidate}")
            
            if has_image and has_question and has_answer:
                test_samples.append(normalized_sample)
        
        print(f"\n📊 Found {len(test_samples)} potentially valid samples out of {min(5, len(raw_dataset))} checked")
        
        if len(test_samples) == 0:
            print("❌ No valid samples found in first 5 samples!")
            print("Please check your data format and image paths.")
            
        # Now apply the actual filtering
        def final_validation(sample):
            try:
                # Normalize sample
                normalized_sample = dict(sample)
                if 'image_path' in sample and 'image' not in sample:
                    normalized_sample['image'] = sample['image_path']
                if 'prompt' in sample and 'question' not in sample:
                    normalized_sample['question'] = sample['prompt']
                if 'text' in sample and 'question' not in sample:
                    normalized_sample['question'] = sample['text']
                if 'response' in sample and 'answer' not in sample:
                    normalized_sample['answer'] = sample['response']
                if 'output' in sample and 'answer' not in sample:
                    normalized_sample['answer'] = sample['output']
                
                # Check required fields
                if not all(key in normalized_sample for key in ['image', 'question', 'answer']):
                    return False
                
                if not all(normalized_sample[key] for key in ['image', 'question', 'answer']):
                    return False
                
                # Check image exists
                image_candidates = [
                    os.path.join(self.image_root, normalized_sample['image']),
                    os.path.join(self.image_root, normalized_sample['image'].lstrip('images/')),
                    os.path.join(self.image_root, 'images', normalized_sample['image']),
                    os.path.join(self.image_root, 'images', normalized_sample['image'].lstrip('images/')),
                    normalized_sample['image'] if os.path.isabs(normalized_sample['image']) else None
                ]
                
                for candidate in image_candidates:
                    if candidate and os.path.exists(candidate):
                        return True
                
                return False
                
            except Exception:
                return False
        
        # Apply filtering to the HuggingFace dataset
        print("Starting dataset filtering...")
        self.dataset = raw_dataset.filter(final_validation)
        print(f"After filtering, {len(self.dataset)} valid samples remain")
        
        if len(self.dataset) == 0:
            print("\n❌ CRITICAL: No valid samples found!")
            print("This usually means:")
            print("1. Image paths are incorrect")
            print("2. Data format doesn't match expected structure")
            print("3. All images are missing")
            
            # Show directory contents for debugging
            print(f"\nContents of image_root ({self.image_root}):")
            if os.path.exists(self.image_root):
                for item in os.listdir(self.image_root)[:10]:
                    print(f"  - {item}")
            else:
                print("  Directory does not exist!")
            
            raise ValueError("No valid samples found after filtering. Check your data format and image paths.")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if idx >= len(self.dataset):
            raise IndexError("Index out of range")
        
        sample = self.dataset[idx]
        
        # Fix image path construction - use the same logic as validation
        image_candidates = [
            os.path.join(self.image_root, sample['image']),
            os.path.join(self.image_root, sample['image'].lstrip('images/')),
            os.path.join(self.image_root, 'images', sample['image']),
            os.path.join(self.image_root, 'images', sample['image'].lstrip('images/')),
            sample['image'] if os.path.isabs(sample['image']) else None
        ]
        
        image_path = None
        for candidate in image_candidates:
            if candidate and os.path.exists(candidate):
                image_path = candidate
                break
        
        if not image_path:
            raise FileNotFoundError(f"Image not found for sample {idx}. Tried: {[c for c in image_candidates if c]}")
        
        # Format as chat messages for Qwen2-VL
        messages = [
            {
                "role": "user", 
                "content": [
                    {"type": "image", "image": image_path}, 
                    {"type": "text", "text": sample["question"]}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": sample["answer"]}
                ]
            }
        ]
        
        # Apply chat template
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        # Process vision info
        image_inputs, video_inputs = process_vision_info(messages)
        
        # Tokenize and process
        inputs = self.processor(
            text=[text], 
            images=image_inputs, 
            videos=video_inputs, 
            padding=True, 
            return_tensors="pt",
            max_length=2048,
            truncation=True
        )
        
        # Prepare labels (for causal language modeling, labels = input_ids)
        inputs["labels"] = inputs["input_ids"].clone()
        
        # Squeeze batch dimension since we're processing one sample
        return {k: v.squeeze(0) if v.dim() > 1 else v for k, v in inputs.items()}

    def filter(self, filter_func):
        """Add filter method to the custom dataset class"""
        self.dataset = self.dataset.filter(filter_func)
        return self


class VLMDataCollator:
    def __init__(self, processor, max_seq_len: int = 2048):
        self.processor = processor
        self.max_seq_len = max_seq_len

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("Empty batch provided to collator")
        
        # Pad and stack tensors
        batch = {}
        
        # Get all keys from first example
        keys = examples[0].keys()
        
        for key in keys:
            tensors = [example[key] for example in examples]
            
            if key in ["input_ids", "labels"]:
                # Pad sequences
                max_len = min(max(t.shape[0] for t in tensors), self.max_seq_len)
                padded_tensors = []
                
                for tensor in tensors:
                    if tensor.shape[0] > max_len:
                        # Truncate
                        padded_tensor = tensor[:max_len]
                    else:
                        # Pad
                        pad_length = max_len - tensor.shape[0]
                        if key == "labels":
                            # Pad labels with -100 (ignore_index)
                            padded_tensor = torch.cat([
                                tensor, 
                                torch.full((pad_length,), -100, dtype=tensor.dtype)
                            ])
                        else:
                            # Pad input_ids with tokenizer pad_token_id
                            pad_token_id = self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id
                            padded_tensor = torch.cat([
                                tensor,
                                torch.full((pad_length,), pad_token_id, dtype=tensor.dtype)
                            ])
                    padded_tensors.append(padded_tensor)
                
                batch[key] = torch.stack(padded_tensors)
            
            elif key == "attention_mask":
                # Handle attention mask
                max_len = min(max(t.shape[0] for t in tensors), self.max_seq_len)
                padded_tensors = []
                
                for tensor in tensors:
                    if tensor.shape[0] > max_len:
                        padded_tensor = tensor[:max_len]
                    else:
                        pad_length = max_len - tensor.shape[0]
                        padded_tensor = torch.cat([
                            tensor,
                            torch.zeros(pad_length, dtype=tensor.dtype)
                        ])
                    padded_tensors.append(padded_tensor)
                
                batch[key] = torch.stack(padded_tensors)
            
            else:
                # For other tensors (like pixel_values), just stack if possible
                try:
                    batch[key] = torch.stack(tensors)
                except Exception as e:
                    # If stacking fails, try to handle it gracefully
                    print(f"Warning: Could not stack tensors for key {key}: {e}")
                    batch[key] = tensors
        
        return batch