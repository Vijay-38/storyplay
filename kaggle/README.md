# StoryPlay × Kaggle Image Generation

Use Kaggle's free GPU (**T4 x2** or **P100**) to generate vertical **9:16 3D Pixar-style scene images** for StoryPlay, then drop them into `d:\storyplay\public\scenes\`.

## Quick Steps

1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. Click **File → Import Notebook** and upload [`storyplay_kaggle_image_gen.ipynb`](./storyplay_kaggle_image_gen.ipynb).
3. In the right sidebar (**Settings**):
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`)
   - **Internet:** `On`
4. *(Optional)* Upload [`story_prompts.json`](./story_prompts.json) as a Kaggle Dataset if you want to customize prompts without editing notebook cells.
5. Click **Run All**.
   - Default model: `Lykon/dreamshaper-xl-v2-turbo` (`768×1344`, 8 steps — fast on T4!)
   - All 8 scenes generate with consistent character descriptions and fixed seeds.
6. In the **Output** panel, download `storyplay_scenes.zip`.
7. Extract the `.jpg` files straight into:
   ```text
   d:\storyplay\public\scenes\
   ```
8. Play them immediately in StoryPlay (`npm.cmd run dev`) or animate them into **9:16 MP4 clips** using the local offline Video AI in `ai_backend`!

## Swapping Models on Kaggle

You can change `model_id` in `story_prompts.json` to try other SDXL checkpoints:
- `Lykon/dreamshaper-xl-v2-turbo` *(default — fast 3D/cinematic style)*
- `stabilityai/stable-diffusion-xl-base-1.0` *(higher steps: 25–30, CFG 6.5)*
- `cagliostrolab/animagine-xl-3.1` *(anime visual-novel style)*
