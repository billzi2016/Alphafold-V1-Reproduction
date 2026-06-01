from pathlib import Path

import numpy as np

from af1_repro.cli import main


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _write_toy_pdb(path: Path, length: int) -> None:
    lines = []
    for idx in range(length):
        x = 3.8 * idx
        lines.append(
            "ATOM  {atom_id:5d}  CA  GLY A{res_id:4d}    "
            "{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C".format(
                atom_id=idx + 1,
                res_id=idx + 1,
                x=x,
                y=0.0,
                z=0.0,
            )
        )
    lines.append("END")
    _write_text(path, "\n".join(lines) + "\n")


def test_cli_pipeline(tmp_path: Path) -> None:
    fasta = tmp_path / "toy.fasta"
    msa = tmp_path / "toy.msa"
    native = tmp_path / "toy_native.pdb"
    features_only = tmp_path / "features_only.npz"
    sample = tmp_path / "sample.npz"
    manifest = tmp_path / "train.yaml"
    inference = tmp_path / "pred.npz"
    rr_output = tmp_path / "pred.rr"
    folded = tmp_path / "pred.pdb"
    history = tmp_path / "pred.history.json"
    report_prefix = tmp_path / "report"
    config = tmp_path / "training.yaml"

    _write_text(fasta, ">toy\nACDE\n")
    _write_text(msa, "ACDE\nACDE\nACDE\n")
    _write_toy_pdb(native, 4)

    assert (
        main(
            [
                "build-features",
                "--fasta",
                str(fasta),
                "--msa",
                str(msa),
                "--output",
                str(features_only),
            ]
        )
        == 0
    )
    assert features_only.exists()

    assert main(
        [
            "prepare-dataset",
            "--fasta",
            str(fasta),
            "--msa",
            str(msa),
            "--native-pdb",
            str(native),
            "--output",
            str(sample),
            "--manifest",
            str(manifest),
        ]
    ) == 0

    config.write_text(
        "\n".join(
            [
                "dataset:",
                f"  train_manifest: {manifest}",
                f"  valid_manifest: {manifest}",
                "training:",
                "  batch_size: 1",
                "  epochs: 1",
                "  learning_rate: 0.001",
                "  num_workers: 0",
                f"  output_dir: {tmp_path / 'ckpt'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert main(["train", "--config", str(config), "--device", "cpu"]) == 0
    checkpoint = tmp_path / "ckpt" / "last.pt"
    assert checkpoint.exists()

    assert (
        main(
            [
                "infer-distogram",
                "--sample",
                str(sample),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(inference),
                "--rr-output",
                str(rr_output),
            ]
        )
        == 0
    )
    payload = np.load(inference)
    assert "distogram_logits" in payload.files
    assert rr_output.exists()

    assert (
        main(
            [
                "fold",
                "--prediction",
                str(inference),
                "--output-pdb",
                str(folded),
                "--history-output",
                str(history),
                "--steps",
                "20",
            ]
        )
        == 0
    )
    assert folded.exists()
    assert history.exists()

    assert (
        main(
            [
                "evaluate",
                "--pred",
                str(folded),
                "--native",
                str(native),
                "--output-prefix",
                str(report_prefix),
            ]
        )
        == 0
    )
    assert report_prefix.with_suffix(".json").exists()


def test_run_pipeline(tmp_path: Path) -> None:
    fasta = tmp_path / "toy.fasta"
    msa = tmp_path / "toy.msa"
    native = tmp_path / "toy_native.pdb"
    workdir = tmp_path / "run_workdir"

    _write_text(fasta, ">toy\nACDE\n")
    _write_text(msa, "ACDE\nACDE\nACDE\n")
    _write_toy_pdb(native, 4)

    assert (
        main(
            [
                "run",
                "--fasta",
                str(fasta),
                "--msa",
                str(msa),
                "--native-pdb",
                str(native),
                "--workdir",
                str(workdir),
                "--epochs",
                "1",
            ]
        )
        == 0
    )
    assert (workdir / "checkpoints" / "last.pt").exists()
    assert (workdir / "inference" / "prediction.npz").exists()
    assert (workdir / "folded" / "prediction.pdb").exists()
