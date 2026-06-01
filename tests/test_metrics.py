import numpy as np

from af1_repro.evaluation.metrics import gdt_ts, lddt, tm_score


def test_metrics_identity_case() -> None:
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert tm_score(coords, coords) > 0.99
    assert gdt_ts(coords, coords) > 0.99
    assert lddt(coords, coords) > 0.99
