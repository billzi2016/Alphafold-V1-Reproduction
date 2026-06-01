import torch

from af1_repro.models.af1_model import AF1Model, AF1ModelConfig


def test_model_forward_shapes() -> None:
    model = AF1Model(AF1ModelConfig(input_dim=8, seq_dim=16, pair_dim=16, num_pair_blocks=2))
    residue_features = torch.randn(2, 5, 8)
    outputs = model(residue_features)
    assert outputs["distogram_logits"].shape == (2, 5, 5, 64)
    assert outputs["background_distogram_logits"].shape == (2, 5, 5, 64)
    assert outputs["torsion_logits"].shape == (2, 5, 36)

