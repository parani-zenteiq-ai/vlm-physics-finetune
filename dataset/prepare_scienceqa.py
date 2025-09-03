import os
import json
import requests
from datasets import load_dataset
from PIL import Image
from io import BytesIO

def save_pil_image(img, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    img.save(local_path)

def write_jsonl(path, examples, split_name):
    with open(path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples):
            img_field = ex["image"]
            # Determine if it's a PIL image or a URL
            if isinstance(img_field, Image.Image):
                img = img_field
                filename = f"{split_name}_{i}.png"
                local_path = os.path.join("data/images", filename)
                save_pil_image(img, local_path)
                rel_path = f"images/{filename}"  # Keep the 'images/' prefix
            elif isinstance(img_field, str) and img_field.startswith("http"):
                # If it's a URL: download
                try:
                    resp = requests.get(img_field, timeout=5)
                    resp.raise_for_status()
                    img = Image.open(BytesIO(resp.content)).convert("RGB")
                    filename = os.path.basename(img_field).split("?")[0]
                    local_path = os.path.join("data/images", filename)
                    save_pil_image(img, local_path)
                    rel_path = f"images/{filename}"  # Keep the 'images/' prefix
                except Exception as e:
                    print(f"[WARN] Skipping due to failed URL: {img_field} ({e})")
                    continue
            else:
                print(f"[WARN] Skipping unsupported image type: {type(img_field)}")
                continue

            # Write entry
            f.write(json.dumps({
                "image": rel_path,
                "question": ex["question"],
                "answer": ex.get("solution", ex.get("answer", "")) or ""
            }, ensure_ascii=False) + "\n")

def main():
    print("Loading ScienceQA dataset...")
    ds = load_dataset("derek-thomas/ScienceQA")
    splits = [("train", ds["train"]), ("validation", ds["validation"])]
    os.makedirs("data/images", exist_ok=True)

    for split_name, split_data in splits:
        examples = [ex for ex in split_data if ex.get("image") is not None]
        print(f"{split_name}: {len(examples)} examples with images")

        # Map split_name to the desired output filename
        out_path = f"data/{'train.jsonl' if split_name == 'train' else 'val.jsonl'}"
        write_jsonl(out_path, examples, split_name)
        print(f"→ Saved JSONL: {out_path}")

if __name__ == "__main__":
    main()