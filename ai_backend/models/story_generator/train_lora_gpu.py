"""
GPU QLoRA Fine-Tuning Script for Story Generator (Qwen2.5-1.5B-Instruct / Llama-3.2-1B).
Run on an NVIDIA GPU (Colab / Kaggle / RunPod):
    pip install -r ../../requirements_gpu_train.txt
    python train_lora_gpu.py
"""

from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = str(Path(__file__).resolve().parent / "data" / "story_dataset.jsonl")
OUTPUT_DIR = str(Path(__file__).resolve().parent / "artifacts" / "qwen_story_lora")


def format_example(ex):
    prompt = (
        f"Generate a Hinglish interactive campus story episode JSON for "
        f"genre={ex['genre']}, vibe={ex['vibe']}, title={ex['title']}."
    )
    return {"text": f"<|user|>\n{prompt}\n<|assistant|>\n{ex}\n"}


def main():
    ds = load_dataset("json", data_files=DATA_PATH, split="train").map(format_example)
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype="float16")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=5,
        save_strategy="epoch",
    )
    trainer = SFTTrainer(model=model, train_dataset=ds, dataset_text_field="text", max_seq_length=512, args=args)
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved Story Generator LoRA adapter to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
