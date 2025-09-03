# prompts.py
from typing import Dict, List

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise physics tutor specializing in thermal physics. "
    "Explain step-by-step, use correct units, and show intermediate reasoning briefly."
)

def build_messages(image_path: str, question: str, answer: str = None, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> List[Dict]:
    """
    Build a chat-style message list compatible with HF vision-language chat templates.
    The image is referenced as a content block of type 'image'.
    """
    user_prompt = (
        "Analyze the image and answer the thermal/physics question. "
        "If data is missing, state assumptions clearly.\n\n"
        f"Question: {question}"
    )
    msgs = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},  # processor will load pixels
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs
