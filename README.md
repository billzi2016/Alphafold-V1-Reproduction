# AlphaFold v1 Reproduction

This project reproduces the AlphaFold v1 / CASP13 pipeline. The goal is to provide a modern PyTorch-based engineering implementation that covers the full chain of feature construction, model training, inference, structure optimization, and evaluation.

## Current Status

The repository already has the foundational project skeleton in place, including:

- Project configuration and dependency management
- CLI entry points
- Logging and provenance tracking
- FASTA parsing and cleaning
- Data path and resource validation
- Feature tensor construction
- A minimal trainable PyTorch loop
- The main distogram inference, RR export, folding, and evaluation pipeline

The following areas will continue to be added or improved:

- A network architecture closer to the original paper
- More complete integration with external tools
- More fine-grained benchmarking and data workflows

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -r requirements/torch.txt
pip install -r requirements/dev.txt
pip install -e .
```

## Common Commands

```bash
af1 inspect-env
af1 inspect-data --config configs/databases.yaml
af1 parse-fasta path/to/example.fasta
af1 build-features --fasta path/to/target.fasta --msa path/to/target.msa
af1 prepare-dataset --fasta path/to/target.fasta --msa path/to/target.msa --native-pdb path/to/native.pdb --output outputs/datasets/sample.npz --manifest data/manifests/train.yaml
af1 train --config configs/training.yaml --device cpu
af1 validate --config configs/training.yaml --device cpu
af1 infer-distogram --sample outputs/datasets/sample.npz --checkpoint outputs/checkpoints/last.pt --checkpoint outputs/checkpoints/replica2.pt --output outputs/inference/sample_pred.npz --rr-output outputs/inference/sample_pred.rr
af1 fold --prediction outputs/inference/sample_pred.npz --output-pdb outputs/folded/sample_pred.pdb --history-output outputs/folded/sample_pred.history.json --steps 200 --restarts 3
af1 evaluate --pred outputs/folded/sample_pred.pdb --native path/to/native.pdb --output-prefix outputs/evaluation/sample
```

Notes:

- `infer-distogram` accepts repeated `--checkpoint` arguments for multi-replica ensemble inference
- `prepare-dataset` currently requires an explicit `--native-pdb` to generate supervised labels from the real structure
- The `run` subcommand is already implemented and chains `prepare-dataset -> train -> infer-distogram -> fold -> evaluate`

## Directory Overview

- `configs/`: runtime, training, inference, and folding configuration
- `docker/`: container environment files
- `scripts/`: batch scripts and helper entry points
- `src/af1_repro/`: core source code
- `tests/`: tests
- `data/`: input and intermediate data directories
- `outputs/`: training, inference, folding, and evaluation artifact directories

## Principles

- Reproduce the real method without introducing fabricated results
- Keep core logic in the codebase thoroughly documented with Chinese comments
- Use explicit configuration and validation for external databases
