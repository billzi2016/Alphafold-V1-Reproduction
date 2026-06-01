import torch

from af1_repro.models.af1_model import AF1Model, AF1ModelConfig
from af1_repro.training.loop import train_step


def test_training_step_runs() -> None:
    model = AF1Model(AF1ModelConfig(input_dim=8, seq_dim=16, pair_dim=16, num_pair_blocks=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = {
        "features": {
            "residue_features": torch.randn(2, 5, 8),
        },
        "labels": {
            "distogram_bins": torch.zeros((2, 5, 5), dtype=torch.long),
            "background_distogram_bins": torch.zeros((2, 5, 5), dtype=torch.long),
            "torsion_bins": torch.zeros((2, 5), dtype=torch.long),
        },
        "metadata": [{}, {}],
        "lengths": torch.tensor([5, 5]),
    }
    metrics = train_step(model, batch, optimizer, device=torch.device("cpu"))
    assert "loss" in metrics
    assert metrics["loss"] > 0.0
