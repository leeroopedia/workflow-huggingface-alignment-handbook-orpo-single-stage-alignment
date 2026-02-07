# ORPO Single-Stage Alignment

> Align a language model in one training stage using Odds Ratio Preference Optimization — no reference model, no separate SFT step.

## Overview

### What is this?

This workflow trains a language model to follow instructions and align with human preferences in a **single training run**. It uses ORPO (Odds Ratio Preference Optimization), a technique that combines supervised fine-tuning and preference alignment into one step. Instead of the traditional two-stage pipeline (SFT then DPO), ORPO modifies the language modeling loss with an odds-ratio penalty that simultaneously teaches instruction-following and preference alignment.

### Why use this?

Traditional alignment pipelines require two separate stages — first supervised fine-tuning (SFT), then a preference optimization step like DPO. This means:
- Training and managing two separate runs
- Storing an intermediate SFT checkpoint
- Loading a reference model during DPO (doubling GPU memory)

ORPO eliminates all three problems. It saves ~50% GPU memory (no reference model), removes the intermediate checkpoint, and simplifies the pipeline to a single command. This makes it practical to align very large models (e.g., Mixtral 8x22B at 141B parameters) that would otherwise be infeasible with DPO.

### When to use this?

Use this workflow when:
- You want a simpler alignment pipeline with fewer moving parts
- Memory constraints make maintaining a reference model impractical (large models)
- You have a preference dataset with both chosen and rejected responses
- You want to skip managing separate SFT and DPO stages

**Example use cases:**
- Aligning a base Mixtral or Llama model with preference data in one pass
- Quick alignment experiments where pipeline simplicity matters
- Training on clusters where GPU memory is the bottleneck

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 16 GB VRAM (for small models)
- For large models (e.g., Mixtral 8x22B): multi-node setup with FSDP

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-alignment-handbook-orpo-single-stage-alignment.git
cd workflow-huggingface-alignment-handbook-orpo-single-stage-alignment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default config (Qwen2-0.5B on ultrafeedback, single GPU)
python scripts/train.py --config config/default.yaml

# With accelerate for multi-GPU
accelerate launch --config_file config/accelerate/fsdp.yaml \
    scripts/train.py --config config/default.yaml

# Override any parameter from the command line
python scripts/train.py --config config/default.yaml \
    --learning_rate 1e-6 --num_train_epochs 3
```

---

## Project Structure

```
workflow-huggingface-alignment-handbook-orpo-single-stage-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default training config (small model)
│   ├── accelerate/
│   │   ├── single_gpu.yaml             # Single-GPU accelerate config
│   │   └── fsdp.yaml                   # Multi-GPU FSDP accelerate config
│   └── experiments/
│       └── zephyr_141b_orpo.yaml       # Reference config for Mixtral 8x22B
├── src/
│   └── orpo_alignment/
│       ├── __init__.py                 # Public API
│       ├── data/
│       │   ├── __init__.py
│       │   └── dataset.py              # Preference dataset loading
│       ├── models/
│       │   ├── __init__.py
│       │   └── model_loader.py         # Model & tokenizer loading
│       ├── training/
│       │   ├── __init__.py
│       │   ├── configs.py              # ScriptArguments & ORPOConfig
│       │   └── trainer.py              # ORPO training loop
│       └── utils/
│           ├── __init__.py
│           └── config_loader.py        # YAML config helper
├── scripts/
│   ├── train.py                        # Main training entry point
│   └── evaluate.py                     # Post-training evaluation
└── tests/
    └── test_configs.py                 # Configuration tests
```

**Why this structure?** This follows standard ML training project conventions — configs are separated from code, the source library (`src/orpo_alignment/`) is organized by responsibility (data, models, training), and entry-point scripts live in `scripts/`. This makes it straightforward to extend (e.g., add new datasets or experiment configs) without touching core code.

---

## Configuration

All training parameters are specified in YAML config files under `config/`. Any YAML key can also be overridden from the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path | `Qwen/Qwen2-0.5B-Instruct` |
| `dataset_name` | HuggingFace dataset with chosen/rejected columns | `trl-lib/ultrafeedback_binarized` |
| `beta` | ORPO odds-ratio penalty weight (higher = stronger alignment) | `0.05` |
| `learning_rate` | Learning rate | `5e-7` |
| `lr_scheduler_type` | LR scheduler | `inverse_sqrt` |
| `max_length` | Maximum sequence length | `2048` |
| `max_prompt_length` | Maximum prompt length (remainder for response) | `1792` |
| `num_train_epochs` | Number of training epochs | `1` |
| `gradient_checkpointing` | Trade compute for memory | `true` |
| `optim` | Optimizer (use `adamw_bnb_8bit` for memory savings) | `adamw_torch` |
| `push_to_hub` | Push final model to HuggingFace Hub | `false` |
| `chat_template` | Custom Jinja2 chat template for the tokenizer | `null` |

### Accelerate Configs

| Config | Use case |
|--------|----------|
| `config/accelerate/single_gpu.yaml` | Single GPU with BF16 mixed precision |
| `config/accelerate/fsdp.yaml` | Multi-GPU with Fully Sharded Data Parallel |

---

## Detailed Usage

### Step-by-Step Guide

1. **Choose a base model** — any causal LM on HuggingFace (e.g., `mistralai/Mistral-7B-v0.1`).

2. **Select a preference dataset** — must have `chosen` and `rejected` columns with chat message dicts. Examples:
   - `trl-lib/ultrafeedback_binarized`
   - `argilla/distilabel-capybara-dpo-7k-binarized`

3. **Create or modify a config** — copy `config/default.yaml` and adjust parameters.

4. **Launch training:**
   ```bash
   # Single GPU
   python scripts/train.py --config config/your_config.yaml

   # Multi-GPU with FSDP
   accelerate launch --config_file config/accelerate/fsdp.yaml \
       scripts/train.py --config config/your_config.yaml
   ```

5. **Evaluate the result:**
   ```bash
   python scripts/evaluate.py --model_path outputs/your-model --interactive
   ```

### Using LoRA / QLoRA

ORPO supports parameter-efficient fine-tuning via PEFT. Add these flags:

```bash
python scripts/train.py --config config/default.yaml \
    --use_peft --lora_r 32 --lora_alpha 16
```

### Pushing to HuggingFace Hub

Set `push_to_hub: true` and `hub_model_id: your-username/model-name` in your config, or pass them as CLI flags.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Syntax Check

```bash
python -m py_compile scripts/train.py
python -m py_compile scripts/evaluate.py
```

---

## References

- [ORPO Paper — Odds Ratio Preference Optimization (Hong et al., 2024)](https://arxiv.org/abs/2403.07691)
- [Alignment Handbook — HuggingFace](https://github.com/huggingface/alignment-handbook)
- [TRL Documentation — ORPOTrainer](https://huggingface.co/docs/trl)
- [Zephyr 141B-A35b ORPO Blog Post](https://huggingface.co/blog/mlabonne/orpo-llama-3)

---

## License

Apache License 2.0 — see the [Alignment Handbook repository](https://github.com/huggingface/alignment-handbook) for the original license.
