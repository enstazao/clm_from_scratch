# CLM Reproduction Project

## Objective
Reproduce the CLM-8B decision model using a frozen
Qwen3-8B encoder and contrastive learning.

## Development Principles
- Follow spec-driven development.
- Read the relevant specification before writing code.
- Implement one specification at a time.
- Keep code simple, modular, and readable.
- Use descriptive variable and function names.
- Add simple comments explaining important operations.
- Explain tensor dimensions where necessary.
- Avoid unnecessary abstractions and dependencies.
- Reuse existing code instead of duplicating it.

## Development Environment

- Write the complete implementation locally on Mac M3.
- Do not execute code or tests at the current stage.
- Do not download models or large datasets.
- Prepare requirements.txt and environment setup scripts.
- Support CUDA, MPS, and CPU where appropriate.
- Execute tests only after explicit approval.
- Use cloud GPUs only after the implementation is ready.

## Research Principles
- Keep the Qwen3-8B encoder frozen.
- Reuse publicly released embeddings.
- Prevent training and evaluation data leakage.
- Record hyperparameters, seeds, losses, and metrics.
- Ensure all experiments are reproducible.

## Development Workflow

1. Read the specification.
2. Propose an implementation plan.
3. Wait for approval.
4. Implement the code.
5. Write tests without executing them.
6. Review code and specification compliance.
7. Suggest a Git commit message.
8. Execute tests only after explicit approval.

## Git Rules
- Use small, meaningful commits.
- Follow Conventional Commits naming.
- Do not commit datasets, checkpoints, or credentials.
- Do not commit or push without approval.
- Do not commit like Claude did it. 
