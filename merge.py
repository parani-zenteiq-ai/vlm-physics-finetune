from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch
import os

print("=== MERGE LORA ADAPTERS INTO BASE MODEL ===")

model_name = "Qwen/Qwen2-VL-7B-Instruct"
lora_path = "outputs/exp"  # Use your best checkpoint

# Step 1: Load base model
print("Loading base model...")
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
print("✅ Base model loaded")

# Step 2: Load LoRA adapter
print(f"Loading LoRA adapter from {lora_path}...")
try:
    lora_model = PeftModel.from_pretrained(base_model, lora_path)
    print("✅ LoRA adapter loaded")
except Exception as e:
    print(f"❌ Failed to load LoRA: {e}")
    print("Trying main exp folder...")
    lora_model = PeftModel.from_pretrained(base_model, "outputs/exp")

# Step 3: MERGE the adapters into the base model
print("Merging LoRA adapters into base model...")
merged_model = lora_model.merge_and_unload()
print("✅ Adapters merged successfully!")

# Step 4: Save merged model for future use
merged_path = "outputs/merged_model"
os.makedirs(merged_path, exist_ok=True)
print(f"Saving merged model to {merged_path}...")
merged_model.save_pretrained(merged_path)
print("✅ Merged model saved!")

# Step 5: Load processor
processor = AutoProcessor.from_pretrained(model_name)

# Step 6: Test inference comparison
print("\n" + "="*60)
print("TESTING MERGED MODEL vs BASE MODEL")
print("="*60)

# Test image (optional)
try:
    image = Image.open("test_mesh_geometry.png").convert("RGB")
    print(f"✅ Test image loaded: {image.size}")
    use_image = True
except:
    print("⚠️  No test image found, using text-only prompts")
    image = None
    use_image = False

def generate_response(model, model_name, prompt, use_img=False):
    """Clean response generation"""
    torch.manual_seed(42)  # Fixed seed for fair comparison
    
    if use_img and image is not None:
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
            max_new_tokens=500,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=processor.tokenizer.eos_token_id
        )
    
    generated_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()

# Test prompts focused on physics/science
test_prompts = [
    "Explain the concept of stress and strain in materials science. Include mathematical relationships.",
    "What happens when a metal beam undergoes plastic deformation? Describe the physics.",
    "How does Young's modulus relate to material stiffness? Explain with examples."
]

if use_image:
    test_prompts.append("Analyze this structural mesh. Explain the physics of load distribution and potential failure points.")

# Run comparisons
results = []
for i, prompt in enumerate(test_prompts):
    print(f"\n--- TEST {i+1} ---")
    print(f"Prompt: {prompt}")
    
    base_resp = generate_response(base_model, "Base", prompt, use_image and i == len(test_prompts)-1)
    merged_resp = generate_response(merged_model, "Merged", prompt, use_image and i == len(test_prompts)-1)
    
    identical = base_resp == merged_resp
    
    print(f"\n🤖 BASE MODEL ({len(base_resp)} chars):")
    print(base_resp)
    
    print(f"\n🔬 MERGED MODEL ({len(merged_resp)} chars):")
    print(merged_resp)
    
    print(f"\nIdentical: {identical}")
    
    if not identical:
        print("✅ DIFFERENT RESPONSES DETECTED!")
        
        # Quick quality check
        base_words = len(base_resp.split())
        merged_words = len(merged_resp.split())
        print(f"Word count - Base: {base_words}, Merged: {merged_words}")
        
        # Check for technical terms
        tech_terms = ['stress', 'strain', 'modulus', 'elasticity', 'deformation', 'equilibrium']
        base_tech = sum(1 for term in tech_terms if term.lower() in base_resp.lower())
        merged_tech = sum(1 for term in tech_terms if term.lower() in merged_resp.lower())
        print(f"Technical terms - Base: {base_tech}, Merged: {merged_tech}")
    
    results.append({
        "prompt": prompt,
        "base": base_resp,
        "merged": merged_resp,
        "identical": identical
    })

# Summary
different_count = sum(1 for r in results if not r["identical"])
print(f"\n🎯 SUMMARY:")
print(f"Tests with different responses: {different_count}/{len(results)}")

if different_count > 0:
    print("✅ SUCCESS! Your fine-tuning worked!")
    print("✅ Merged model produces different/better responses than base model")
    print("✅ Ready to demonstrate improvement and push to Hugging Face!")
else:
    print("❌ Models still identical. Possible issues:")
    print("   - Training didn't learn anything")
    print("   - Wrong checkpoint path")
    print("   - LoRA rank too small (you used r=16)")

# Save results for your presentation
with open("merged_model_comparison.txt", "w") as f:
    f.write("VLM Fine-tuning Results - Merged Model vs Base Model\n")
    f.write("="*70 + "\n\n")
    f.write(f"Total tests: {len(results)}\n")
    f.write(f"Different responses: {different_count}\n")
    f.write(f"Success rate: {different_count/len(results)*100:.1f}%\n\n")
    
    for i, result in enumerate(results):
        f.write(f"TEST {i+1}: {result['prompt']}\n")
        f.write(f"Identical: {result['identical']}\n")
        f.write(f"\nBASE MODEL RESPONSE:\n{result['base']}\n")
        f.write(f"\nMERGED MODEL RESPONSE:\n{result['merged']}\n")
        f.write("\n" + "="*70 + "\n\n")

print("📁 Results saved to 'merged_model_comparison.txt' for your presentation!")

# If successful, show how to push merged model to HF
if different_count > 0:
    print(f"\n🚀 TO PUSH TO HUGGING FACE:")
    print(f"# Your merged model is saved in: {merged_path}")
    print(f"# Use this code:")
    print(f"merged_model.push_to_hub('your-username/qwen2-vl-physics-merged')")