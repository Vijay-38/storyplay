"""
Fine-tune Qwen/Qwen2.5-3B-Instruct with 4-bit QLoRA on Hugging Face dataset:
    https://huggingface.co/datasets/iblamemohit/Hinglish_Stories

Designed to run on a free Kaggle GPU (Tesla T4 16GB / P100).

Usage on Kaggle:
    !git clone https://github.com/Vijay-38/storyplay.git
    %cd storyplay/kaggle
    !pip install -q torch transformers datasets peft accelerate bitsandbytes trl
    !python train_hinglish_story_lora.py --epochs 2 --max_samples 2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def detect_text(row: dict) -> str:
    """Auto-extract story text from iblamemohit/Hinglish_Stories regardless of exact column names."""
    # Common paired columns
    if row.get("instruction") and row.get("output"):
        inp = f"\n{row['input']}" if row.get("input") else ""
        return f"<|user|>\n{row['instruction']}{inp}\n<|assistant|>\n{row['output']}"
    if row.get("prompt") and row.get("completion"):
        return f"<|user|>\n{row['prompt']}\n<|assistant|>\n{row['completion']}"
    if row.get("title") and row.get("story"):
        return f"<|user|>\nWrite a Hinglish story titled: {row['title']}\n<|assistant|>\n{row['story']}"
    if row.get("title") and row.get("text"):
        return f"<|user|>\nWrite a Hinglish story titled: {row['title']}\n<|assistant|>\n{row['text']}"

    # Common single-column names
    for col in ("story", "text", "content", "hinglish_story", "output", "response"):
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            return f"<|user|>\nWrite an engaging Roman-script Hinglish story.\n<|assistant|>\n{val.strip()}"

    # Fallback: join all non-empty string values
    parts = [str(v).strip() for v in row.values() if isinstance(v, str) and str(v).strip()]
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Train StoryPlay QLoRA on iblamemohit/Hinglish_Stories")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset_id", type=str, default="iblamemohit/Hinglish_Stories")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/hinglish_story_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = use full dataset")
    args = parser.parse_args()

    print(f"Loading dataset: {args.dataset_id}")
    ds = load_dataset(args.dataset_id, split="train")
    print("Dataset columns:", ds.column_names)
    print("Total rows:", len(ds))

    if args.max_samples > 0 and args.max_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(args.max_samples))
        print(f"Subsampled to {len(ds)} rows")

    print(f"Sample formatted text:\n{detect_text(ds[0])[:300]}...\n")

    print(f"Loading tokenizer & 4-bit quantized model: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def tokenize_fn(batch):
        texts = []
        keys = list(batch.keys())
        n = len(batch[keys[0]])
        for i in range(n):
            row = {k: batch[k][i] for k in keys}
            texts.append(detect_text(row) + tokenizer.eos_token)
        return tokenizer(
            texts,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )

    tokenized_ds = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    print("Starting QLoRA fine-tuning...")
    trainer.train()

    print(f"Saving LoRA adapter & tokenizer to: {out_dir}")
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Quick sanity-check generation
    model.eval()
    prompt = "<|user|>\nWrite a short dramatic Hinglish college romance story opening.\n<|assistant|>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=160, do_sample=True, temperature=0.85, top_p=0.9)
    print("\n=== SAMPLE GENERATED STORY ===")
    print(tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
