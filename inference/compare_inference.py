from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image
import torch

# Load processor (shared between models)
model_name = "Qwen/Qwen2-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_name)

# Load base model
base_model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
print("Base model loaded successfully.")

# Load fine-tuned model with LoRA adapters
lora_path = "outputs/exp"  # Your fine-tuned path
try:
    fine_tuned_model = PeftModel.from_pretrained(base_model, lora_path, device_map="auto")
    print("Fine-tuned model with LoRA adapters loaded successfully.")
except Exception as e:
    print(f"Error loading fine-tuned model: {e}")
    exit(1)

# Test image and prompt
image_path = "test_mesh_geometry.png"
prompt = "Analyze the physics of this mesh geometry under an applied load. Explain the stress distribution, deformation behavior, and equilibrium conditions step by step, using technical terms like strain, tension, and equilibrium."

# Verify image
try:
    image = Image.open(image_path).convert("RGB")
    print(f"Image loaded: Size {image.size}")
except Exception as e:
    print(f"Error loading image: {e}")
    exit(1)

# Function to generate response
def generate_response(model, model_name_str):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=[image], videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
    print(f"{model_name_str} Input IDs length: {inputs['input_ids'].shape[1]}, Pixel values: {inputs['pixel_values'].shape}")

    try:
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,  # Allow detailed response
                temperature=0.7,
                do_sample=True
            )
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, outputs)]
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return output_text[0]
    except Exception as e:
        print(f"Error generating {model_name_str} response: {e}")
        return "Generation failed."

# Generate and compare responses
print("\nGenerating responses...")
base_response = generate_response(base_model, "Base Model")
fine_tuned_response = generate_response(fine_tuned_model, "Fine-Tuned Model")

# Display comparison
print("\n=== Comparison of Responses ===")
print("Base Model Response:\n", base_response)
print("\nFine-Tuned Model Response:\n", fine_tuned_response)

# Optional: Save to file for slides
with open("response_comparison.txt", "w") as f:
    f.write("=== Comparison of Responses ===\n")
    f.write("Base Model Response:\n" + base_response + "\n\n")
    f.write("Fine-Tuned Model Response:\n" + fine_tuned_response + "\n")
print("Responses saved to 'response_comparison.txt' for your slides.")