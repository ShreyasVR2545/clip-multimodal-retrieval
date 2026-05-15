# CLIP Multimodal Retrieval System

Semantic image search engine combining OpenAI's CLIP with FAISS vector indexing, plus LoRA-based domain adaptation for satellite imagery. Built to demonstrate practical competency with vision-language models, parameter-efficient fine-tuning, and retrieval system design.

![Demo Screenshot](assets/demo_screenshot.png)

---

## What This Does

| Component | Description |
|-----------|-------------|
| **Zero-Shot Classifier** | Classifies CIFAR-100 images using only text labels — no training data, no fine-tuning |
| **Semantic Search Engine** | Encodes ~5,000 images into CLIP's embedding space, indexes them with FAISS, retrieves by natural language query |
| **LoRA Fine-Tuning** | Adapts CLIP's vision encoder to satellite imagery (EuroSAT) by training only 0.32% of parameters |
| **Gradio Demo** | Interactive text-to-image search with toggle between base and fine-tuned models |

## Architecture

```
                    ┌──────────────────┐
  "sunset over     │   CLIP Text      │
   mountains"  ──▶ │   Encoder        │──▶ text embedding (512d)
                    └──────────────────┘            │
                                                    │ cosine
                                                    │ similarity
                    ┌──────────────────┐            │
  gallery images   │   CLIP Vision    │            ▼
  (5,000 imgs) ──▶ │   Encoder        │──▶ FAISS Index ──▶ top-k results
                    │  + LoRA adapters │    (flat IP)
                    └──────────────────┘
```

## Quick Start

```bash
# Clone and install
git https://github.com/ShreyasVR2545/clip-multimodal-retrieval
cd clip-multimodal-retrieval
pip install -r requirements.txt

# Run everything (downloads datasets automatically)
python run_all.py --device cuda

# Or run stages individually:
python scripts/run_zero_shot.py        # ~2 min on GPU
python scripts/build_index.py          # ~1 min
python scripts/train_lora.py           # ~10 min on GPU
python scripts/evaluate_retrieval.py   # ~3 min

# Launch the demo
python app.py --share
```

## Results

### Zero-Shot Classification (CIFAR-100)

No training — CLIP classifies 10,000 test images using text prompts alone.

| Metric | Score |
|--------|-------|
| Top-1 Accuracy | **64.20%** |
| Top-5 Accuracy | **88.12%** |

> *Expected: ~63% top-1, ~89% top-5 for ViT-B/32. State of the art with ensembled prompts reaches ~68%.*

### LoRA Fine-Tuning (EuroSAT)

Domain adaptation to satellite imagery with minimal parameter overhead.

| Metric | Value |
|--------|-------|
| Base model parameters | 151M |
| LoRA trainable parameters | **491,520 (~492k)** |
| Parameter efficiency | **0.32%** of total |
| Training time | **~9 min** on RTX 5070 |
| Best validation accuracy | **98.46%** |

### Retrieval Quality (Precision@5)

| Model | Precision@5 | Δ |
|-------|------------|---|
| Base CLIP | 0.517 | — |
| + LoRA (EuroSAT) | **0.977** | **+0.460 (+89.1%)** |

## Project Structure

```
clip-multimodal-retrieval/
├── config.py                  # All hyperparameters in one place
├── app.py                     # Gradio demo
├── run_all.py                 # End-to-end pipeline runner
├── requirements.txt
│
├── models/
│   ├── __init__.py            # CLIPWrapper — encode images/text, compute similarity
│   └── lora_finetune.py       # LoRA adapter setup, contrastive training loop
│
├── data/
│   └── __init__.py            # CIFAR-100 + EuroSAT loaders and prompt templates
│
├── retrieval/
│   └── __init__.py            # FAISS index build/search/save/load
│
├── evaluation/
│   └── __init__.py            # Zero-shot accuracy, precision@k, comparison reports
│
├── scripts/
│   ├── run_zero_shot.py       # Evaluate zero-shot on CIFAR-100
│   ├── build_index.py         # Build FAISS gallery index
│   ├── train_lora.py          # Fine-tune vision encoder with LoRA
│   └── evaluate_retrieval.py  # Base vs fine-tuned retrieval comparison
│
└── outputs/                   # Generated at runtime
    ├── faiss_index/           # Saved FAISS indexes
    ├── checkpoints/           # LoRA adapter weights
    └── results/               # JSON evaluation reports
```

## Design Decisions

**Why FAISS flat index instead of approximate search?**
At 5,000 vectors, exact search is instantaneous (<1ms). Approximate indexes (IVF, HNSW) add complexity without benefit below ~100k vectors. The code supports swapping in `IndexIVFFlat` via config for larger galleries.

**Why LoRA instead of full fine-tuning?**
LoRA trains ~0.32% of parameters while achieving comparable accuracy. This is the standard approach for adapting foundation models when compute or data is limited. The adapter weights are ~1.2MB vs ~340MB for the full model.

**Why contrastive loss instead of classification?**
Fine-tuning with CLIP's original contrastive objective preserves the multimodal alignment between vision and text encoders. A classification head would only improve single-task accuracy and break the text-query retrieval capability.

**Why freeze the text encoder?**
The text encoder already understands natural language well. Adapting only the vision encoder teaches CLIP what satellite images *look like* while keeping its language understanding intact. This is standard practice in CLIP adaptation literature.

## Technical Details

- **Model:** `openai/clip-vit-base-patch32` (ViT-B/32, 151M params)
- **LoRA config:** rank=8, alpha=16, targeting `q_proj` and `v_proj` in vision attention layers
- **Training:** AdamW optimizer, linear warmup + cosine decay, gradient clipping at 1.0
- **Index:** FAISS `IndexFlatIP` on L2-normalized embeddings (dot product = cosine similarity)
- **Datasets:** CIFAR-100 (100 classes, 60k images), EuroSAT (10 classes, 27k satellite images)

## Resume Bullet Points

```
• Built CLIP-based multimodal retrieval system achieving 64.2% top-1 zero-shot accuracy
  on CIFAR-100 (100 classes, no training data)

• Implemented FAISS semantic search over 5,000-image gallery with natural language
  queries, achieving 0.977 precision@5 with LoRA-adapted embeddings

• Fine-tuned CLIP vision encoder with LoRA (0.32% parameters, 492k/151M) on satellite
  imagery, improving retrieval precision@5 by 89% over base model

• Designed end-to-end pipeline: embedding → FAISS indexing → LoRA adaptation →
  Gradio demo with base/fine-tuned model toggle
```

## License

MIT

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) — Contrastive Language-Image Pre-training
- [HuggingFace PEFT](https://github.com/huggingface/peft) — Parameter-Efficient Fine-Tuning
- [FAISS](https://github.com/facebookresearch/faiss) — Facebook AI Similarity Search
- [EuroSAT](https://github.com/phelber/eurosat) — Satellite image classification dataset
