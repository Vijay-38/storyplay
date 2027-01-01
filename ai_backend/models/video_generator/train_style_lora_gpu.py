"""
GPU LoRA Style Training Script for StoryPlay Video Generator (LTX-Video / Wan2.1 / AnimateDiff).
Reads data/video_style_manifest.json and prepares/runs LoRA fine-tuning on an NVIDIA GPU.

Usage on Colab / Kaggle / RunPod:
    pip install -r ../../requirements_gpu_train.txt
    python train_style_lora_gpu.py
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "data" / "video_style_manifest.json"


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print("=== StoryPlay 3D Campus Video Style LoRA Config ===")
    print(f"Target family : {manifest['model_family']}")
    print(f"Style trigger : {manifest['style_trigger']}")
    print(f"Resolution    : {manifest['resolution']} (9:16 portrait)")
    print(f"Frames / FPS  : {manifest['num_frames']} frames @ {manifest['fps']} fps")
    print(f"Dataset count : {len(manifest['samples'])} captioned keyframes")
    print("\nTo launch training with Diffusers/PEFT on an A100/L4/T4 GPU:")
    print("  accelerate launch train_text_to_image_lora_sdxl.py \\")
    print("    --pretrained_model_name_or_path=Lightricks/LTX-Video \\")
    print(f"    --caption_column=prompt --output_dir={BASE_DIR / 'artifacts' / 'video_style_lora'}")


if __name__ == "__main__":
    main()
