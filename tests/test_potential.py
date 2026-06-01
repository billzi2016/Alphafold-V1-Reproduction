import numpy as np

from af1_repro.folding.potential import build_pair_restraints, expected_distance_map


def test_expected_distance_map_shape() -> None:
    logits = np.zeros((4, 4, 8), dtype=np.float32)
    distances = expected_distance_map(logits)
    assert distances.shape == (4, 4)
    restraints = build_pair_restraints(distances, top_k=3)
    assert len(restraints) == 3

