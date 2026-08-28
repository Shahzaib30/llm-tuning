# LLM Tuning: Supervised Fine-Tuning & Alignment Notes (SFT, DPO)

Hands-on experiments in fine-tuning and aligning a small open-weight LLM
(`Qwen/Qwen3-0.6B`) using Hugging Face TRL, covering Supervised Fine-Tuning (SFT) with
LoRA and conceptual/exploratory notes on Direct Preference Optimization (DPO).

## What's Actually Here

### 1. SFT — "Henglish" Translator (implemented, trained)

`SFT_Project.py` fine-tunes `Qwen/Qwen3-0.6B` with LoRA (r=8, alpha=16, targeting
`q/k/v/o_proj`) via `trl.SFTTrainer` on `SFT_Project_Dataset.json`, to turn stiff
corporate English into casual, friendly Hinglish — with the model explaining its
translation reasoning inside `<think>` tags first.

The trained adapter is checked into `henglish_lora_model/`. Run it with:

```bash
python SFT_Project.py           # train
python SFT_TEST_Project.py      # load the adapter and generate a sample translation
```

### 2. DPO — Concept Notes (exploratory, not a trained pipeline)

`DPO_Trainer.ipynb` is a short, worked explanation of *why* DPO complements SFT
(SFT only ever reinforces correct examples; DPO also actively pushes the model away
from a "rejected" response and toward a "chosen" one) — not a full training run.

### 3. Getting-Started Notebooks

- `TRL_Getting-Started.ipynb` — first look at the TRL library.
- `Datasets_format.ipynb` — how TRL expects SFT/preference datasets to be shaped.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install torch transformers trl peft datasets accelerate
```

(No `requirements.txt` is checked in yet — the imports actually used across the
scripts/notebooks are `torch`, `transformers`, `trl`, `peft`, and `datasets`.)

## Model Weights

The trained LoRA adapter lives directly in `henglish_lora_model/` (adapter config +
safetensors, a few hundred MB). No Git LFS is required — it's a small adapter, not
full model weights.

## Tech Stack

Python, PyTorch, Hugging Face Transformers, TRL, PEFT/LoRA, Qwen3-0.6B.

## Roadmap

A full RLHF/PPO or RLOO reinforcement-learning stage (reward model + online RL) is a
planned next step, not yet implemented in this repo.
