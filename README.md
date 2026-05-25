# LLM Tuning: Supervised Fine-Tuning & Alignment (SFT, DPO, RLHF)

This repository contains university-level projects focused on fine-tuning and aligning Large Language Models (LLMs). It covers the standard alignment pipeline, including Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO), and Reinforcement Learning from Human Feedback (RLHF/PPO).

## 🚀 Overview

The goal of this project is to take a base LLM and guide it through three critical stages of modern training:
1. **Supervised Fine-Tuning (SFT):** Teaching the model how to follow specific instructions.
2. **Direct Preference Optimization (DPO):** Aligning the model with human preferences using pairwise data (cleaner, more stable alternative to RLHF).
3. **Reinforcement Learning (RLHF/PPO/RLOO):** Optimizing the model's outputs using a reward model and reinforcement learning algorithms like PPO or RLOO (REINFORCE Leave-One-Out).

---

## 🔧 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd llm-tuning
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️‍♂️ Training Pipelines

### 1. Supervised Fine-Tuning (SFT)
Trains the base model on instructional datasets (e.g., Alpaca format) using LoRA/QLoRA for parameter-efficient fine-tuning.
* **Run:** `python src/train_sft.py`

### 2. Direct Preference Optimization (DPO)
Aligns the SFT model directly on pairwise choice data (chosen vs. rejected responses) without needing a separate reward model.
* **Run:** `python src/train_dpo.py`

### 3. Reinforcement Learning (RLHF / RLOO)
Uses online reinforcement learning (PPO or RLOO variance-reduction techniques) to maximize scores given by a custom reward model.
* **Run:** `python src/train_rlhf.py`

---

## 💾 Model Weights (.pth)

The trained weights (ranging between 50MB to 80MB due to LoRA adapters) are stored directly in this repository for grading convenience.

If you are cloning this repository, ensure you have **Git LFS** installed, or download them manually from the `weights/` directory.

---

## 📊 Results & Evaluation

*(Pro-tip: Replace this with your project's specific metrics, loss curves, or generation examples)*


| Method | Win Rate % (vs Base) | Avg. Response Length | Training Time |
| :--- | :---: | :---: | :---: |
| **Base Model** | — | 120 tokens | — |
| **SFT** | 65% | 150 tokens | ~1.5 hours |
| **DPO** | 78% | 135 tokens | ~2 hours |
| **RLOO** | 82% | 140 tokens | ~3.5 hours |

---

## 🛠️ Built With

* **Hugging Face** (Transformers, PEFT, TRL, Accelerate)
* **PyTorch** (Core Deep Learning Framework)
* **Weights & Biases** (Experiment Tracking)