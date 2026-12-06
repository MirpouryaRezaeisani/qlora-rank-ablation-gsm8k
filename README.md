# Empirical Ablation Study: Effect of LoRA Rank on Mathematical Reasoning (GSM8K)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace PEFT](https://img.shields.io/badge/PEFT-QLoRA-yellow.svg)](https://github.com/huggingface/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end controlled experiment investigating how **LoRA rank ($r \in \{4, 16, 64\}$)** impacts multi-step mathematical reasoning accuracy, optimization dynamics, and GPU memory footprint when fine-tuning **Qwen2.5-1.5B-Instruct** with **4-bit NF4 QLoRA** on a single consumer GPU (NVIDIA Tesla T4, 16GB VRAM).

> **Headline Finding:** Under a fixed 1-epoch, 2,500-example fine-tuning budget, **QLoRA with $r=4$ (0.30% trainable parameters) matched $r=64$ (4.57% trainable parameters — 16× larger)** at **44.50% exact-match accuracy** (+22.0 percentage points over the zero-shot baseline), while consuming **2.48 GB less peak VRAM** and running **12% faster at inference**.

---

## 1. Research Motivation

Parameter-Efficient Fine-Tuning (PEFT) methods such as QLoRA enable adapting Large Language Models under tight compute budgets. However, selecting the adapter rank $r$ involves a non-trivial trade-off:
- **Low rank ($r=4$):** Minimal memory and parameter footprint, but risks underfitting complex multi-step reasoning.
- **High rank ($r=64$):** Greater expressive capacity and faster initial loss reduction, but increases VRAM overhead and risks overfitting or degrading base capabilities on small fine-tuning splits.

This repository isolates the effect of LoRA rank while holding the base model, quantization scheme, dataset split, learning rate schedule, and decoding protocol strictly constant.

---

## 2. Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Quantization** | 4-bit NormalFloat (`nf4`) with double quantization, FP16 compute |
| **Adapter Targets** | All attention & MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| **Ablation Variable** | LoRA Rank $r \in \{4, 16, 64\}$ with scaling $\alpha = 2r$ |
| **Dataset** | `openai/gsm8k` (2,500 training examples, 200 held-out test examples, seed=42) |
| **Loss Function** | Completion-only Causal LM Cross-Entropy (prompt tokens masked with `-100`) |
| **Optimizer & Schedule** | `paged_adamw_8bit`, Cosine LR (`2e-4`), Warmup = 15 steps, Effective Batch Size = 16, 1 Epoch (157 steps) |
| **Decoding & Metric** | Greedy decoding (`do_sample=False`, `max_new_tokens=256`), Exact-Match numerical extraction (`####`) |
| **Hardware** | Single NVIDIA Tesla T4 GPU (16 GB VRAM) |

---

## 3. Results

![QLoRA Ablation Results](assets/qlora_ablation_results.png)

| Config | Rank | Trainable Params | Trainable (%) | Train Time (min) | Peak VRAM (GB) | Eval Time (sec) | GSM8K Accuracy (%) | Final Train Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Baseline | 0 | 0 | 0.00% | 0.00 | 2.03 | 241.6 | 22.50% | — |
| **QLoRA (r=4)** | **4** | **4,616,192** | **0.30%** | **13.27** | **6.20** | **334.8** | **44.50%** | **0.3970** |
| QLoRA (r=16) | 16 | 18,464,768 | 1.18% | 13.24 | 7.25 | 377.9 | 44.00% | 0.3912 |
| QLoRA (r=64) | 64 | 73,859,072 | 4.57% | 13.46 | 8.68 | 380.6 | 44.50% | 0.3865 |

---

## 4. Qualitative Error Analysis

Comparing the **Zero-Shot Baseline (22.50%)** against the most parameter-efficient top configuration (**QLoRA `r=4`, 44.50%**) on the 200-problem held-out GSM8K test slice (`results/error_analysis.json`):

- **Problems fixed by QLoRA (`Baseline ✗ -> QLoRA ✓`):** **66** (33.0% of test set)
- **Regressions (`Baseline ✓ -> QLoRA ✗`):** **22** (11.0% of test set)
- **Persistent failures (`Baseline ✗ -> QLoRA ✗`):** **89** (44.5% of test set)
- **Consistently solved (`Baseline ✓ -> QLoRA ✓`):** **23** (11.5% of test set)

The **66 fixed cases vs. 22 regressions** yield a net gain of **+44 solved problems (+22.0%)**, while revealing that even lightweight rank-4 fine-tuning induces mild forgetting on problems the base model already solved zero-shot.

---

## 5. Key Takeaways

1. **Higher Rank ≠ Better Generalization:** Scaling LoRA rank 16× from $r=4$ (4.6M params) to $r=64$ (73.9M params) produced **zero accuracy gain** (44.50% vs. 44.50%). This empirically supports the low-intrinsic-rank hypothesis: adapting an instruction-tuned model to GSM8K's reasoning style requires a very small subspace.
2. **Optimization vs. Generalization Divergence:** In the training loss curves, $r=64$ converged faster early (step 10 loss: `0.576` vs. `0.706` for $r=4$) and reached a lower final training loss (`0.3865` vs. `0.3970`), yet failed to translate lower cross-entropy loss into higher held-out exact-match accuracy.
3. **Compute & Memory Trade-offs:** Wall-clock training time was nearly rank-invariant (~13.2–13.5 min per run) because forward/backward passes through the 4-bit quantized base weights dominate compute. However, peak VRAM scaled noticeably from **6.20 GB ($r=4$)** to **8.68 GB ($r=64$)** (+40%), and unmerged adapter inference latency grew by 13.7% (334.8s vs. 380.6s).
4. **Pareto-Optimal Choice:** Across all tested settings, **$r=4$** sat strictly on the Pareto frontier for accuracy per trainable parameter and accuracy per GB of VRAM.

---

## 6. Methodological Notes & Limitations

- **Baseline Prompt Formatting & Token Budget:** The zero-shot baseline scored 22.50%—lower than Qwen2.5-1.5B-Instruct's reported benchmark score—because evaluation used a raw completion prompt (`Question: ... Answer:`) rather than Qwen's native ChatML template, with `max_new_tokens=256`. Verbose zero-shot chain-of-thought generations can truncate before emitting the `####` final answer, meaning a substantial portion of QLoRA's +22% gain reflects **format and conciseness alignment** in addition to mathematical reasoning improvement.
- **Subset Evaluation:** Evaluation was conducted on a fixed 200-problem slice of GSM8K (`test[:200]`) to fit end-to-end reproducibility within ~75 minutes on a free Colab T4 GPU.

---

## 7. Reproducibility

1. Open `notebooks/qlora_gsm8k_ablation.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells sequentially (~70 minutes total runtime). All metrics, adapter weights, loss histories, plots, and error logs are automatically saved.

---

## 8. Future Work

- Re-run evaluation using Qwen2.5's native chat template and an increased generation budget (`max_new_tokens=512`) across the full 1,319-sample GSM8K test split to disentangle format alignment from pure reasoning gains.
- Compare QLoRA against **DoRA** and **rsLoRA** under identical parameter budgets, and test whether **KL-divergence regularization** or general-instruction data replay reduces the 22 observed regressions.
- Measure the effect of inference-time self-consistency (`Majority@k`) on top of the $r=4$ adapter.
