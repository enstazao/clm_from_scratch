# clm_from_scratch

A reproduction of the CLM-8B contrastive decision model. The Qwen3-8B encoder is kept frozen, and only two small projection heads are trained, on publicly released precomputed embeddings.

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
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
pytest tests/

python scripts/download_data.py --dataset both --dry-run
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

| Model | Test top-1 accuracy | Reference |
|-------|---------------------|-----------|
| Pre-trained CLM | TODO | 52.1% |
| Mid-trained CLM | TODO | 69.2% |

Training time and cost: TODO

Limitations: TODO

## References

- https://contrastive-lm.notion.site
- https://github.com/Contrastive-LM/CLM
- https://huggingface.co/Contrastive-LM/CLM-v0.1-8B
- https://github.com/VizuaraAI/system-one-from-scratch
