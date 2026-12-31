# clm_from_scratch

A reproduction of the CLM-8B contrastive decision model. The Qwen3-8B encoder is kept frozen, and only two small projection heads are trained, on publicly released precomputed embeddings.

**Trained model:** [enstazao/clm-8b-reproduction](https://huggingface.co/enstazao/clm-8b-reproduction). The mid-trained model is in [`midtraining/`](https://huggingface.co/enstazao/clm-8b-reproduction/tree/main/midtraining) and the pre-trained model in [`pretraining/`](https://huggingface.co/enstazao/clm-8b-reproduction/tree/main/pretraining).

## Model

```mermaid
flowchart LR
    Q[Question embedding<br/>4096-d, frozen Qwen3-8B] --> SH[State head<br/>4096→1536→1536→512]
    A[Answer embedding<br/>4096-d, frozen Qwen3-8B] --> AH[Action head<br/>4096→1536→1536→512]
    SH --> S[scaled cosine<br/>exp·logit_scale, max 100]
    AH --> S
    S --> L[Bidirectional InfoNCE]
```

## Pipeline

```mermaid
flowchart LR
    D[download_data.py<br/>pinned HF revisions] --> P[Pre-training<br/>in-batch negatives<br/>30k steps]
    P -->|best.pt| M[Mid-training<br/>+ hard negatives<br/>1344 steps]
    P --> E[evaluate.py<br/>held-out Q&A test]
    M --> E
```

Held-out split: `shard_00` chunk 27 is used for validation and chunks 28–29 for test. Their documents are excluded from all training data. Each evaluation question has 11 candidates: the correct answer and 10 hard negatives, as in the original evaluation. Questions with fewer negatives are left out.

## Usage

```bash
bash scripts/setup_env.sh && source .venv/bin/activate

python scripts/download_data.py --dataset both --dry-run   # ~1.2 TB
python scripts/download_data.py --dataset both
python scripts/train.py --config configs/pretrain.yaml
python scripts/train.py --config configs/midtrain.yaml
python scripts/evaluate.py --config configs/midtrain.yaml \
    --checkpoint runs/midtraining/checkpoints/best.pt --output results/midtraining_test.json
```

## Layout

| Path | Contents |
|------|----------|
| `specs/` | Specifications (system, data, model, training, evaluation) |
| `src/` | Model, losses, dataset, trainer, evaluation |
| `scripts/` | Download, training and evaluation entry points |
| `configs/` | Pre-training and mid-training YAML |
| `tests/` | Unit tests with synthetic data |

## Results

Results on the held-out test set: 189,050 questions, each with 11 candidates (1 correct answer, 10 hard negatives).

| Model | Test top-1 accuracy | Original CLM | Independent reproduction |
|-------|---------------------|--------------|--------------------------|
| Pre-trained CLM | **51.9%** | 52.1% | 50.7% |
| [Mid-trained CLM](https://huggingface.co/enstazao/clm-8b-reproduction/tree/main/midtraining) | **68.0%** | 69.2% | 68.5% |

| | Pre-training | Mid-training |
|---|---|---|
| Steps | 30,000 (best checkpoint at step 21,000) | 1,344 |
| Final training loss | 1.48 | 1.64 |
| Training time (1× RTX A6000) | 3.1 h | 0.6 h |

Limitations:
- The public hard-negative release has 26.7M of the original 30M negatives. This is the most likely cause of the 1.2-point gap after mid-training.
- The held-out questions are our own split, not the original paper's set of about 100K questions.
- Single run, seed 42.

## References

- https://contrastive-lm.notion.site
- https://github.com/Contrastive-LM/CLM
- https://huggingface.co/Contrastive-LM/CLM-v0.1-8B
- https://github.com/VizuaraAI/system-one-from-scratch
