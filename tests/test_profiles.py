import numpy as np

from af1_repro.features.profiles import encode_msa, non_gapped_profile, weighted_profile
from af1_repro.features.reweight import compute_sequence_weights


def test_weighted_profile_shape() -> None:
    msa = encode_msa(["ACD-", "ACD-", "ACE-"])
    weights = compute_sequence_weights(msa)
    profile = weighted_profile(msa, weights)
    assert profile.shape == (4, 21)
    non_gap = non_gapped_profile(profile)
    assert non_gap.shape == (4, 20)
    np.testing.assert_allclose(non_gap.sum(axis=1), np.ones(4), atol=1e-5)

