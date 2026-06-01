"""训练入口封装。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from af1_repro.config import load_yaml_config
from af1_repro.datasets.casp13 import Casp13FeatureDataset
from af1_repro.datasets.collate import collate_feature_records
from af1_repro.models.af1_model import AF1Model, AF1ModelConfig
from af1_repro.provenance import ProvenanceRecord
from af1_repro.training.checkpoint import save_checkpoint
from af1_repro.training.loop import train_step, validation_step
from af1_repro.training.metrics import AverageMeter
from af1_repro.utils.io import write_json


@dataclass(slots=True)
class TrainArtifacts:
    model: AF1Model
    optimizer: torch.optim.Optimizer
    train_loader: DataLoader[Any]
    valid_loader: DataLoader[Any] | None
    output_dir: Path


def _build_model_from_dataset(dataset: Casp13FeatureDataset) -> AF1Model:
    sample = dataset[0]
    input_dim = int(sample.features["residue_features"].shape[-1])
    return AF1Model(AF1ModelConfig(input_dim=input_dim))


def prepare_training(config_path: str | Path) -> TrainArtifacts:
    config = load_yaml_config(config_path)
    dataset_cfg = config["dataset"]
    train_dataset = Casp13FeatureDataset(dataset_cfg["train_manifest"])
    valid_loader = None
    valid_manifest = dataset_cfg.get("valid_manifest")
    if valid_manifest and Path(valid_manifest).exists():
        valid_dataset = Casp13FeatureDataset(valid_manifest)
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=config["training"]["num_workers"],
            collate_fn=collate_feature_records,
        )

    model = _build_model_from_dataset(train_dataset)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        collate_fn=collate_feature_records,
    )
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return TrainArtifacts(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        valid_loader=valid_loader,
        output_dir=output_dir,
    )


def run_training(config_path: str | Path, device: str = "cpu") -> dict[str, float]:
    artifacts = prepare_training(config_path)
    config = load_yaml_config(config_path)
    model = artifacts.model.to(device)
    optimizer = artifacts.optimizer
    epochs = int(config["training"]["epochs"])
    train_meter = AverageMeter()
    valid_meter = AverageMeter()
    train_history: list[dict[str, float]] = []
    valid_history: list[dict[str, float]] = []

    step = 0
    for epoch in range(epochs):
        epoch_train = AverageMeter()
        for batch in artifacts.train_loader:
            metrics = train_step(model, batch, optimizer, torch.device(device))
            train_meter.update(metrics["loss"])
            epoch_train.update(metrics["loss"])
            step += 1
        train_history.append({"epoch": float(epoch), "loss": epoch_train.average})

        if artifacts.valid_loader is not None:
            epoch_valid = AverageMeter()
            for batch in artifacts.valid_loader:
                metrics = validation_step(model, batch, torch.device(device))
                valid_meter.update(metrics["loss"])
                epoch_valid.update(metrics["loss"])
            valid_history.append({"epoch": float(epoch), "loss": epoch_valid.average})

    save_checkpoint(
        artifacts.output_dir / "last.pt",
        model=model,
        optimizer=optimizer,
        step=step,
        extra_state={
            "train_loss": train_meter.average,
            "valid_loss": valid_meter.average,
        },
    )
    summary = {
        "train_loss": train_meter.average,
        "valid_loss": valid_meter.average,
        "steps": float(step),
    }
    write_json(artifacts.output_dir / "training_summary.json", summary)
    write_json(
        artifacts.output_dir / "loss_history.json",
        {
            "train": train_history,
            "valid": valid_history,
        },
    )
    ProvenanceRecord(
        command=["af1", "train", "--config", str(config_path), "--device", device],
        config_paths=[str(config_path)],
        inputs={
            "train_manifest": str(config["dataset"]["train_manifest"]),
            "valid_manifest": str(config["dataset"].get("valid_manifest", "")),
        },
        outputs={
            "checkpoint": str(artifacts.output_dir / "last.pt"),
            "summary": str(artifacts.output_dir / "training_summary.json"),
            "history": str(artifacts.output_dir / "loss_history.json"),
        },
    ).write(artifacts.output_dir / "training.provenance.json")
    return summary
