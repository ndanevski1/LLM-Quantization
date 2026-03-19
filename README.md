# Layer-Wise Quantization Sensitivity Analysis
**Uncovering Precision Cliffs in Large Language Models (Mistral-7B)**

This repository contains the experimental pipeline for mapping the "functional anatomy" of Large Language Models. By systematically quantizing individual transformer layers to 4-bit precision (NF4) while keeping the rest of the network in 16-bit (BF16), this project identifies the specific architectural depths where factual knowledge is stored and where precision loss triggers catastrophic semantic drift.

## 🚀 The TL;DR

Uniform post-training quantization (like shrinking a whole model to 4-bit) saves massive amounts of VRAM but often destroys reasoning and factual recall. This project proposes a roadmap for **Precision Compression** (mixed-precision hot-patching) by finding the exact layers that break under compression.

**Key Findings:**
* **Quantization Noise as a Regularizer:** Surprisingly, quantizing a single layer to 4-bit often *improved* zero-shot factual recall. The minor rounding errors disrupted the 16-bit baseline's overconfidence in incorrect tokens, allowing the correct answer to surface.
* **The Sensitivity Cliffs:** Layers 11 and 25 of Mistral-7B were identified as true "cliffs." Quantizing these specific layers caused strict, one-way degradation.
* **Targeted Knowledge Corruption:** When compressed layers failed, they did not output gibberish. Instead, they suffered from *Cross-Domain Semantic Drift* (e.g., swapping R's `ggplot2` for Python's `Seaborn`) or *Associative Confusion* (e.g., swapping `The Chi-Lites` for `Chi Coltrane`).

## 🧠 Methodology: The "Isolate and Revert" Strategy

The pipeline executes a surgical sweep across all 32 layers of `Mistral-7B-v0.1`:
1. **Isolate:** Extract a single target layer ($L_i$) to CPU memory.
2. **Compress:** Dynamically replace the layer's `nn.Linear` modules with `bitsandbytes` NormalFloat 4 (NF4) variants. (Saves ~327 MB of VRAM per layer).
3. **Evaluate:** Run batched inference against a custom zero-shot `FACTS Parametric` dataset.
4. **Revert:** Restore the layer to its original `bfloat16` state and proceed to $L_{i+1}$.

*Note: The pipeline uses PyTorch's native Scaled Dot-Product Attention (`sdpa`) to leverage Flash Attention 2 kernels without fragile external dependencies, preventing OOM fragmentation on 14GB GPUs (e.g., NVIDIA L4).*

## 🛠️ Installation & Setup

**Requirements:**
* Python 3.12+
* PyTorch 2.10.0+cu128 (or compatible)
* NVIDIA GPU with at least 14.5 GB VRAM (e.g., L4, T4, A10g)
