import numpy as np

from af1_repro.features.gaps import deletion_probability, gap_matrix
from af1_repro.features.profiles import AA_TO_INDEX, encode_msa
from af1_repro.features.reweight import compute_sequence_weights


def test_gap_features() -> None:
    msa = encode_msa(["ACD-", "A-D-", "ACD-"])
    gaps = gap_matrix(msa, AA_TO_INDEX["-"])
    assert gaps.shape == (3, 4)
    weights = compute_sequence_weights(msa)
    deletion = deletion_probability(msa, AA_TO_INDEX["-"], weights)
    assert deletion.shape == (4,)
    assert np.all(deletion >= 0.0)
    assert np.all(deletion <= 1.0)

