from pathlib import Path

import numpy as np

from af1_repro.datasets.features import load_feature_record
from af1_repro.features.dataset_writer import write_feature_record


def test_write_and_load_feature_record(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.npz"
    write_feature_record(
        sample_path,
        features={
            "residue_features": np.ones((4, 8), dtype=np.float32),
            "residue_index": np.arange(4, dtype=np.int64),
        },
        labels={
            "distogram_bins": np.zeros((4, 4), dtype=np.int64),
            "background_distogram_bins": np.zeros((4, 4), dtype=np.int64),
            "torsion_bins": np.zeros((4,), dtype=np.int64),
        },
        metadata={"target_name": "toy_target"},
    )
    record = load_feature_record(sample_path)
    assert record.features["residue_features"].shape == (4, 8)
    assert record.metadata["target_name"] == "toy_target"

