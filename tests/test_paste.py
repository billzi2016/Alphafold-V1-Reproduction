import torch

from af1_repro.models.paste import paste_pair_crops


def test_paste_pair_crops() -> None:
    crop_a = torch.ones((2, 2, 1))
    crop_b = torch.full((2, 2, 1), 3.0)
    merged = paste_pair_crops([crop_a, crop_b], [0, 1], full_length=3)
    assert merged.shape == (3, 3, 1)
    assert torch.isclose(merged[1, 1, 0], torch.tensor(2.0))
