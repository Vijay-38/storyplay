# Train StoryPlay Qwen2.5-3B Story Generator on Kaggle

Fine-tunes `Qwen/Qwen2.5-3B-Instruct` with 4-bit QLoRA on [`iblamemohit/Hinglish_Stories`](https://huggingface.co/datasets/iblamemohit/Hinglish_Stories).

## Run on Kaggle (GPU T4 x2 / P100, Internet: On)

Paste these into a Kaggle notebook cell:

```python
!git clone https://github.com/Vijay-38/storyplay.git
%cd storyplay/kaggle
!pip install -q transformers datasets peft accelerate bitsandbytes
!python train_hinglish_story_lora.py --epochs 2 --max_samples 2000
```

To train on the **entire dataset**, omit `--max_samples`:

```python
!python train_hinglish_story_lora.py --epochs 2
```

The trained LoRA adapter saves to `/kaggle/working/hinglish_story_lora/`.
