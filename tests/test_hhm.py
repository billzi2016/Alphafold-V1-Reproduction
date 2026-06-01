from pathlib import Path

from af1_repro.features.hhm import parse_hhm_profile


def test_parse_hhm_profile(tmp_path: Path) -> None:
    hhm = tmp_path / "toy.hhm"
    hhm.write_text(
        "\n".join(
            [
                "HMM          A  C  D  E  F  G  H  I  K  L  M  N  P  Q  R  S  T  V  W  Y",
                "A 1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20",
                "0 1 2 3 4 5 6",
                "C 2 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21",
                "1 2 3 4 5 6 7",
                "//",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    profile = parse_hhm_profile(hhm)
    assert profile.shape == (2, 20)
    assert float(profile[0, 0]) == 1.0

