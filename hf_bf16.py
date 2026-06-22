"""
llama32_1b_bf16_verified.py

Loads Llama 3.2 1B with VERIFICATION:
- Shows actual dtype of weights
- Shows if quantized (4-bit or not)
- Shows VRAM usage before/after
- Runs a tiny test inference

Option 1: Pure BF16 (no quantization, high fidelity)
Option 2: 4-bit quantized + BF16 compute (lower VRAM)
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def get_vram_usage():
    """Get current GPU VRAM usage in MB."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024 / 1024
        reserved = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        return allocated, reserved
    return 0, 0


def check_model_info(model, name):
    """Print verification info about the loaded model."""
    print(f"\n=== Verification for {name} ===")

    # Check dtype of a sample weight
    for param in model.parameters():
        if param.dtype is not None:
            print(f"  Weight dtype: {param.dtype}")
            break

    # Check if 4-bit quantized
    if hasattr(model, "quantization_method"):
        print(f"  Quantization method: {model.quantization_method}")
    else:
        # Try to detect from config
        if hasattr(model.config, "quantization_config"):
            qc = model.config.quantization_config
            print(f"  Quantization config present: {qc}")
            if hasattr(qc, "load_in_4bit"):
                print(f"  load_in_4bit: {qc.load_in_4bit}")

    # Check compute dtype if available
    if hasattr(model, "hf_device_map"):
        devices = list(model.hf_device_map.values())
        print(f"  Devices used: {set(devices)}")

    return model


def load_bf16_pure():
    model_id = "meta-llama/Llama-3.2-1B-Instruct"

    print(f"\nLoading {model_id} in PURE BF16...")
    vr_before_alloc, vr_reserved = get_vram_usage()
    print(f"  VRAM before: {vr_before_alloc:.1f} MB allocated / {vr_reserved:.1f} MB total")

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    vr_after_alloc, _ = get_vram_usage()
    print(f"  VRAM after:  {vr_after_alloc:.1f} MB allocated")
    print(f"  VRAM used:   {vr_after_alloc - vr_before_alloc:.1f} MB")

    return model, tokenizer, "BF16 Pure"


def load_4bit_with_bf16_compute():
    model_id = "meta-llama/Llama-3.2-1B-Instruct"

    print(f"\nLoading {model_id} in 4-bit + BF16 compute...")
    vr_before_alloc, vr_reserved = get_vram_usage()
    print(f"  VRAM before: {vr_before_alloc:.1f} MB allocated / {vr_reserved:.1f} MB total")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    vr_after_alloc, _ = get_vram_usage()
    print(f"  VRAM after:  {vr_after_alloc:.1f} MB allocated")
    print(f"  VRAM used:   {vr_after_alloc - vr_before_alloc:.1f} MB")

    return model, tokenizer, "4-bit + BF16 compute"


def test_inference(model, tokenizer, name):
    """Run a tiny test to verify inference works."""
    print(f"\n=== Test Inference for {name} ===")

    test_prompt = "Hello, what is BF16?"
    inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

    print(f"  Input: {test_prompt}")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False
        )

    reply = outputs[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(reply, skip_special_tokens=True)

    print(f"  Output: {text}")
    print(f"  ✓ Inference works correctly!")


def chat(model, tokenizer, name):
    print(f"\n=== Chat with {name} ===")
    print("Type 'quit' or 'exit' to stop.")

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


def main():
    print("=== Llama 3.2 1B with BF16 Verification ===")
    print("Choose loading mode:")
    print("1) Pure BF16 (no quantization, high fidelity, more VRAM)")
    print("2) 4-bit quantized + BF16 compute (lower VRAM, still stable)")

    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":
        model, tokenizer, name = load_bf16_pure()
    elif choice == "2":
        model, tokenizer, name = load_4bit_with_bf16_compute()
    else:
        print("Invalid choice. Exiting.")
        return

    # Verify model info
    check_model_info(model, name)

    # Run a tiny test inference
    test_inference(model, tokenizer, name)

    # Start chat
    chat(model, tokenizer, name)


if __name__ == "__main__":
    main()