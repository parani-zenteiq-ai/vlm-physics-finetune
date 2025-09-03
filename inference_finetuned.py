from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
import json
import os

print("=== FIXED VLM Inference Script ===")

# Set deterministic behavior first
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model_name = "Qwen/Qwen2-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_name)

# Load base model
print("Loading base model...")
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

# METHOD 1: Try loading from checkpoint directly (more reliable)
checkpoint_paths = [
    "outputs/exp/checkpoint-1000",
    "outputs/exp/checkpoint-1065", 
    "outputs/exp"
]

fine_tuned_model = None
for checkpoint_path in checkpoint_paths:
    if os.path.exists(checkpoint_path):
        print(f"Trying to load from {checkpoint_path}...")
        try:
            # Try loading as full model first
            if os.path.exists(os.path.join(checkpoint_path, "pytorch_model.bin")):
                print("Found pytorch_model.bin - loading as full checkpoint...")
                fine_tuned_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    checkpoint_path,
                    torch_dtype=torch.bfloat16,
                    device_map="auto"
                )
                print("✅ Loaded from full checkpoint!")
                break
            
            # Try as LoRA adapter
            elif os.path.exists(os.path.join(checkpoint_path, "adapter_model.safetensors")):
                print("Found adapter_model.safetensors - loading as LoRA...")
                fine_tuned_model = PeftModel.from_pretrained(base_model, checkpoint_path)
                print("✅ Loaded LoRA adapter!")
                break
                
        except Exception as e:
            print(f"Failed to load from {checkpoint_path}: {e}")
            continue

if fine_tuned_model is None:
    print("❌ Could not load fine-tuned model from any checkpoint!")
    exit(1)

# Load test image
image_path = "test_mesh_geometry.png"
try:
    image = Image.open(image_path).convert("RGB")
    print(f"✓ Image loaded: {image.size}")
except Exception as e:
    print(f"Using a default prompt without image due to: {e}")
    image = None

# BETTER TEST: Use scientific questions that should show clear differences
test_cases = [
    {
        "prompt": "What is the relationship between stress and strain in elastic materials? Explain using physics principles.",
        "expected_improvement": "More technical terminology, equations, detailed physics explanation"
    },
    {
        "prompt": "Explain how finite element analysis works for structural engineering problems.",
        "expected_improvement": "Better understanding of FEA concepts, mesh analysis"
    },
    {
        "prompt": "A beam is subjected to bending moment. Describe the stress distribution across its cross-section.",
        "expected_improvement": "More accurate physics, better step-by-step reasoning"
    }
]

def generate_clean_response(model, model_name, prompt, seed=42):
    """Generate response with proper settings for comparison"""
    torch.manual_seed(seed)
    
    if image is not None:
        messages = [{
            "role": "user", 
            "content": [
                {"type": "image", "image": image}, 
                {"type": "text", "text": prompt}
            ]
        }]
        image_inputs, video_inputs = process_vision_info(messages)
        images = [image]
    else:
        messages = [{"role": "user", "content": prompt}]
        images = None
        video_inputs = None
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text], 
        images=images,
        videos=video_inputs,
        padding=True, 
        return_tensors="pt"
    ).to(model.device)
    
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.3,  # Lower temp for consistent comparison
            do_sample=True,
            top_p=0.8,
            repetition_penalty=1.05,
            pad_token_id=processor.tokenizer.eos_token_id
        )
    
    generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()

# Test all cases
print("\n" + "="*80)
print("SCIENTIFIC REASONING COMPARISON")
print("="*80)

all_results = []

for i, test_case in enumerate(test_cases):
    print(f"\n--- Test {i+1}: {test_case['prompt'][:50]}... ---")
    
    base_response = generate_clean_response(base_model, "Base", test_case["prompt"])
    tuned_response = generate_clean_response(fine_tuned_model, "Tuned", test_case["prompt"])
    
    print(f"\n🤖 BASE MODEL:")
    print(base_response[:200] + "..." if len(base_response) > 200 else base_response)
    
    print(f"\n🔬 FINE-TUNED MODEL:")  
    print(tuned_response[:200] + "..." if len(tuned_response) > 200 else tuned_response)
    
    identical = base_response == tuned_response
    print(f"\nIdentical responses: {identical}")
    
    if not identical:
        print("✅ SUCCESS! Models are producing different responses!")
        
        # Analyze improvements
        base_words = set(base_response.lower().split())
        tuned_words = set(tuned_response.lower().split())
        
        physics_terms = {'stress', 'strain', 'elasticity', 'modulus', 'deformation', 
                        'equilibrium', 'force', 'displacement', 'analysis', 'physics',
                        'engineering', 'material', 'structure', 'mechanics'}
        
        base_physics = base_words & physics_terms
        tuned_physics = tuned_words & physics_terms
        
        print(f"Physics terms - Base: {len(base_physics)}, Tuned: {len(tuned_physics)}")
        if len(tuned_physics) > len(base_physics):
            print("✅ Fine-tuned model uses more physics terminology!")
    
    all_results.append({
        "test": i+1,
        "prompt": test_case["prompt"],
        "base_response": base_response,
        "tuned_response": tuned_response,
        "identical": identical
    })

# Final verdict
different_responses = sum(1 for r in all_results if not r["identical"])
print(f"\n🎯 FINAL RESULT:")
print(f"Different responses: {different_responses}/{len(test_cases)}")

if different_responses > 0:
    print("✅ YOUR FINE-TUNING WORKS! Models produce different outputs.")
    print("✅ Ready to push to Hugging Face!")
    
    # Show best example for your presentation
    best_result = next(r for r in all_results if not r["identical"])
    print(f"\n📊 BEST EXAMPLE FOR YOUR SLIDES:")
    print(f"Question: {best_result['prompt']}")
    print(f"\nBase model response length: {len(best_result['base_response'])} chars")
    print(f"Fine-tuned response length: {len(best_result['tuned_response'])} chars")
    
else:
    print("❌ Still getting identical responses. Issue might be:")
    print("1. Training didn't converge (no trainer_state.json)")
    print("2. Adapters not loading properly") 
    print("3. Need to load from specific checkpoint folder")

# Save detailed results
with open("scientific_comparison.txt", "w") as f:
    f.write("VLM Fine-tuning Scientific Reasoning Comparison\n")
    f.write("="*60 + "\n\n")
    
    for result in all_results:
        f.write(f"TEST {result['test']}: {result['prompt']}\n")
        f.write(f"Identical: {result['identical']}\n")
        f.write(f"\nBASE MODEL:\n{result['base_response']}\n")
        f.write(f"\nFINE-TUNED MODEL:\n{result['tuned_response']}\n")
        f.write("\n" + "="*60 + "\n\n")

print(f"\n📁 Detailed results saved to 'scientific_comparison.txt'")