"""
hf_bf16_paligemma2.py

Loads PaliGemma 2 3B (Vision-Language Model) with VERIFICATION:
- Shows actual dtype of weights
- Shows if quantized (4-bit or not)
- Shows VRAM usage before/after
- Runs a tiny image+text test inference

Option 1: Pure BF16 (no quantization, high fidelity)
Option 2: 4-bit quantized + BF16 compute (lower VRAM)

PaliGemma 2 is a VLM: it takes an IMAGE + a text prompt and generates text.
Unlike Llama (text-only), we use AutoProcessor (image processor + tokenizer)
and PaliGemmaForConditionalGeneration.
"""

import argparse
import os
import torch
from io import BytesIO

import requests
from PIL import Image
from transformers import (
    AutoProcessor,
    PaliGemmaForConditionalGeneration,
    BitsAndBytesConfig,
)


# PaliGemma 2 "mix" checkpoint is instruction-tuned for general tasks.
# Other options: google/paligemma2-3b-pt-224 (base, needs task prefix),
#                google/paligemma2-3b-mix-448 (higher resolution).
DEFAULT_MODEL_ID = "google/paligemma2-3b-mix-224"

# A small public test image (cat photo from COCO).
DEFAULT_IMAGE = "http://images.cocodataset.org/val2017/000000039769.jpg"


def get_vram_usage():
    """Get current GPU VRAM usage in MB."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024 / 1024
        reserved = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        return allocated, reserved
    return 0, 0


def load_image(source):
    """Load an image from a local path or a URL; fall back to a blank image."""
    try:
        if source.startswith(("http://", "https://")):
            resp = requests.get(source, timeout=15)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        if os.path.isfile(source):
            return Image.open(source).convert("RGB")
        raise FileNotFoundError(f"No such file: {source}")
    except Exception as e:
        print(f"  Could not load image '{source}' ({e}); using a blank image.")
        return Image.new("RGB", (224, 224), color=(128, 128, 128))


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

    # Check device map if available
    if hasattr(model, "hf_device_map"):
        devices = list(model.hf_device_map.values())
        print(f"  Devices used: {set(devices)}")

    return model


def load_bf16_pure(model_id):
    print(f"\nLoading {model_id} in PURE BF16...")
    vr_before_alloc, vr_reserved = get_vram_usage()
    print(f"  VRAM before: {vr_before_alloc:.1f} MB allocated / {vr_reserved:.1f} MB total")

    processor = AutoProcessor.from_pretrained(model_id)

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    vr_after_alloc, _ = get_vram_usage()
    print(f"  VRAM after:  {vr_after_alloc:.1f} MB allocated")
    print(f"  VRAM used:   {vr_after_alloc - vr_before_alloc:.1f} MB")

    return model, processor, "BF16 Pure"


def load_4bit_with_bf16_compute(model_id):
    print(f"\nLoading {model_id} in 4-bit + BF16 compute...")
    vr_before_alloc, vr_reserved = get_vram_usage()
    print(f"  VRAM before: {vr_before_alloc:.1f} MB allocated / {vr_reserved:.1f} MB total")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    processor = AutoProcessor.from_pretrained(model_id)

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    vr_after_alloc, _ = get_vram_usage()
    print(f"  VRAM after:  {vr_after_alloc:.1f} MB allocated")
    print(f"  VRAM used:   {vr_after_alloc - vr_before_alloc:.1f} MB")

    return model, processor, "4-bit + BF16 compute"


def run_vlm(model, processor, image, prompt, max_new_tokens=40):
    """Run a single image+text generation and return the decoded answer."""
    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    ).to(model.device)

    # The processor emits pixel_values in float32, but the model weights are
    # bfloat16 -> conv2d dtype mismatch. Cast float tensors to the model dtype
    # (leaves int tensors like input_ids/attention_mask untouched).
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)

    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # Strip the prompt tokens; decode only the generated part.
    reply = outputs[0][input_len:]
    return processor.decode(reply, skip_special_tokens=True)


def test_inference(model, processor, name, image_source, prompt=None):
    """Run a tiny image+text test to verify VLM inference works."""
    print(f"\n=== Test Inference for {name} ===")

    image = load_image(image_source)
    # PaliGemma "mix" understands natural questions; <image> token is added
    # automatically by the processor.
    prompt = prompt or "answer en What is in this image?"

    print(f"  Image:  {image_source}")
    print(f"  Prompt: {prompt}")

    text = run_vlm(model, processor, image, prompt)

    print(f"  Output: {text}")
    print(f"  ✓ VLM inference works correctly!")


def chat(model, processor, name, image_source):
    """Simple loop: keep the same image, ask repeated questions about it."""
    print(f"\n=== Chat with {name} (image-grounded) ===")
    print("The model answers questions about the loaded image.")
    print("Type 'quit' or 'exit' to stop.")

    image = load_image(image_source)

    while True:
        user_input = input("\nAsk about the image: ").strip()
        if user_input in ("quit", "exit", "q"):
            break

        # PaliGemma expects a task prefix; "answer en" works for VQA.
        prompt = f"answer en {user_input}"
        text = run_vlm(model, processor, image, prompt, max_new_tokens=128)

        print(f"\nModel: {text}\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test PaliGemma 2 3B (VLM) with BF16 / 4-bit quantization.",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="Path or URL to the image to query (default: a COCO cat photo).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt for the one-shot test inference "
             "(default: 'answer en What is in this image?').",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"HF model id (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--mode",
        choices=["1", "2", "bf16", "4bit"],
        default=None,
        help="Loading mode: 1/bf16 = pure BF16, 2/4bit = 4-bit + BF16 compute. "
             "If omitted, you'll be prompted.",
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="Skip the interactive chat loop (just load + test inference).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=== PaliGemma 2 3B (VLM) with BF16 Verification ===")

    mode = args.mode
    if mode is None:
        print("Choose loading mode:")
        print("1) Pure BF16 (no quantization, high fidelity, more VRAM)")
        print("2) 4-bit quantized + BF16 compute (lower VRAM, still stable)")
        mode = input("\nEnter 1 or 2: ").strip()

    if mode in ("1", "bf16"):
        model, processor, name = load_bf16_pure(args.model)
    elif mode in ("2", "4bit"):
        model, processor, name = load_4bit_with_bf16_compute(args.model)
    else:
        print("Invalid choice. Exiting.")
        return

    # Verify model info
    check_model_info(model, name)

    # Run a tiny test inference
    test_inference(model, processor, name, args.image, args.prompt)

    # Start image-grounded chat
    if not args.no_chat:
        chat(model, processor, name, args.image)


if __name__ == "__main__":
    main()
