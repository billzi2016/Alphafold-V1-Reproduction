import torch

from af1_repro.models.ensemble import average_replica_logits


def test_average_replica_logits() -> None:
    logits = [
        torch.tensor([1.0, 3.0]),
        torch.tensor([3.0, 5.0]),
    ]
    output = average_replica_logits(logits)
    assert torch.allclose(output, torch.tensor([2.0, 4.0]))

