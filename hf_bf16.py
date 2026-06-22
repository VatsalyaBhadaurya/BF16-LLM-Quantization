"""
llama32_1b_bf16.py

Two ways to load Llama 3.2 1B:
1. Pure BF16 (high fidelity, no quantization)
2. 4-bit BitsAndBytes + BF16 compute (lower VRAM, still stable)

Requires:
- A GPU with CUDA support
- Hugging Face access granted for meta-llama models

Install:
pip install torch transformers accelerate bitsandbytes sentencepiece
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# =============================================================================
# OPTION 1: Pure BF16 (no quantization, high fidelity)
# =============================================================================
def load_bf16_pure():
    model_id = "meta-llama/Llama-3.2-1B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,  # BF16 for weights AND compute
        device_map="auto"
    )

    return model, tokenizer, "BF16 Pure"


# =============================================================================
# OPTION 2: 4-bit quantized + BF16 compute (lower VRAM)
# =============================================================================
def load_4bit_with_bf16_compute():
    model_id = "meta-llama/Llama-3.2-1B-Instruct"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 for compute only
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    return model, tokenizer, "4-bit + BF16 compute"


# =============================================================================
# Chat helper
# =============================================================================
def chat(model, tokenizer, name):
    print(f"\n=== Chat with {name} ===")
    print("Type 'quit' or 'exit' to stop. Messages will be sent as user prompts.")

    messages = [
        {"role": "system", "content": "You are a concise helpful assistant."},
    ]

    while True:
        user_input = input("\nYou: ").strip()
        if user_input in ("quit", "exit", "q"):
            break

        messages.append({"role": "user", "content": user_input})

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )

        reply = outputs[0][inputs["input_ids"].shape[-1]:]
        assistant_text = tokenizer.decode(reply, skip_special_tokens=True)

        print(f"\nAssistant: {assistant_text}\n")

        messages.append({"role": "assistant", "content": assistant_text})


# =============================================================================
# Main: choose option and chat
# =============================================================================
def main():
    print("Choose loading mode:")
    print("1) Pure BF16 (no quantization, high fidelity)")
    print("2) 4-bit quantized + BF16 compute (lower VRAM)")

    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":
        model, tokenizer, name = load_bf16_pure()
    elif choice == "2":
        model, tokenizer, name = load_4bit_with_bf16_compute()
    else:
        print("Invalid choice. Exiting.")
        return

    chat(model, tokenizer, name)


if __name__ == "__main__":
    main()