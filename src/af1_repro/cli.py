"""统一命令行入口。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from af1_repro.config import load_yaml_config
from af1_repro.data.manifests import append_sample_manifest
from af1_repro.data.paths import ProjectPaths
from af1_repro.data.validators import validate_database_config
from af1_repro.evaluation.contacts import contact_precision, rr_lines_from_distogram_logits
from af1_repro.evaluation.metrics import gdt_ts, lddt, tm_score
from af1_repro.evaluation.report import (
    write_metrics_csv,
    write_metrics_json,
    write_metrics_markdown,
)
from af1_repro.evaluation.structure import (
    load_ca_coordinates,
    pairwise_distances,
    pseudo_torsion_angles,
)
from af1_repro.fasta.parser import parse_fasta_file
from af1_repro.features.dataset_writer import write_feature_record
from af1_repro.features.hhm import parse_hhm_profile
from af1_repro.features.hhblits import run_hhblits
from af1_repro.features.psiblast import run_psiblast
from af1_repro.features.tensors import build_feature_tensors
from af1_repro.logging import configure_logging
from af1_repro.provenance import ProvenanceRecord


CommandHandler = Callable[[argparse.Namespace], int]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="af1",
        description="AlphaFold v1 / CASP13 方法复现命令行入口。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_env = subparsers.add_parser("inspect-env", help="检查 Python、平台和项目根目录")
    inspect_env.set_defaults(handler=_inspect_env)

    inspect_data = subparsers.add_parser("inspect-data", help="检查数据库配置与路径状态")
    inspect_data.add_argument(
        "--config",
        default="configs/databases.yaml",
        help="数据库 YAML 配置路径",
    )
    inspect_data.set_defaults(handler=_inspect_data)

    parse_fasta = subparsers.add_parser("parse-fasta", help="解析 FASTA 并输出结构化 JSON")
    parse_fasta.add_argument("fasta_path", help="FASTA 文件路径")
    parse_fasta.set_defaults(handler=_parse_fasta)

    train = subparsers.add_parser("train", help="执行训练并输出 checkpoint、summary、provenance")
    train.add_argument("--config", default="configs/training.yaml")
    train.add_argument("--device", default="cpu")
    train.set_defaults(handler=_train)

    validate = subparsers.add_parser("validate", help="执行单次验证并输出指标")
    validate.add_argument("--config", default="configs/training.yaml")
    validate.add_argument("--device", default="cpu")
    validate.set_defaults(handler=_validate)

    prepare_dataset = subparsers.add_parser(
        "prepare-dataset",
        help="根据 FASTA、MSA 和 native PDB 生成真实训练样本",
    )
    prepare_dataset.add_argument("--fasta", required=True)
    prepare_dataset.add_argument("--msa", required=True, help="每行一条已对齐 MSA 序列的文本文件")
    prepare_dataset.add_argument("--native-pdb", required=True)
    prepare_dataset.add_argument("--output", required=True, help="输出样本 `.npz` 路径")
    prepare_dataset.add_argument("--manifest", default="", help="可选样本 manifest 路径")
    prepare_dataset.set_defaults(handler=_prepare_dataset)

    build_features = subparsers.add_parser("build-features", help="构建特征张量并可选落盘")
    build_features.add_argument("--fasta", required=True)
    build_features.add_argument("--msa", default="", help="每行一条已对齐 MSA 序列的文本文件")
    build_features.add_argument("--hhblits-db", default="", help="可选 HHblits 数据库路径")
    build_features.add_argument("--psiblast-db", default="", help="可选 PSI-BLAST 数据库路径")
    build_features.add_argument("--hhm-input", default="", help="可选现成 HHM 文件路径")
    build_features.add_argument("--a3m-output", default="", help="可选 HHblits 输出 A3M 路径")
    build_features.add_argument("--pssm-output", default="", help="可选 PSI-BLAST 输出 PSSM 路径")
    build_features.add_argument("--output", default="", help="可选特征 `.npz` 输出路径")
    build_features.set_defaults(handler=_build_features)

    infer = subparsers.add_parser("infer-distogram", help="加载样本和 checkpoint 执行推理")
    infer.add_argument("--sample", required=True, help="输入样本 `.npz` 路径")
    infer.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="模型 checkpoint，可重复提供以形成多 replica 推理",
    )
    infer.add_argument("--output", required=True, help="输出预测 `.npz` 路径")
    infer.add_argument("--rr-output", default="", help="可选 RR contact 输出路径")
    infer.set_defaults(handler=_infer_distogram)

    fold = subparsers.add_parser("fold", help="根据 distogram 预测生成三维坐标和 PDB")
    fold.add_argument("--prediction", required=True, help="`infer-distogram` 导出的 `.npz` 路径")
    fold.add_argument("--output-pdb", required=True)
    fold.add_argument("--history-output", default="", help="可选优化历史 JSON 路径")
    fold.add_argument("--steps", type=int, default=200)
    fold.add_argument("--restarts", type=int, default=3)
    fold.add_argument("--rosetta-binary", default="", help="可选 Rosetta relax 二进制路径")
    fold.add_argument("--relaxed-output-pdb", default="", help="可选 Rosetta relax 输出 PDB 路径")
    fold.set_defaults(handler=_fold)

    evaluate = subparsers.add_parser("evaluate", help="评估预测结构并输出报告")
    evaluate.add_argument("--pred", required=True)
    evaluate.add_argument("--native", required=True)
    evaluate.add_argument("--output-prefix", default="outputs/evaluation/metrics")
    evaluate.set_defaults(handler=_evaluate)

    run = subparsers.add_parser("run", help="串联 prepare-dataset、train、infer、fold、evaluate")
    run.add_argument("--fasta", required=True)
    run.add_argument("--msa", required=True)
    run.add_argument("--native-pdb", required=True)
    run.add_argument("--workdir", required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--epochs", type=int, default=1, help="一体化主链路默认训练轮数")
    run.set_defaults(handler=_run_pipeline)

    return parser


def _inspect_env(_: argparse.Namespace) -> int:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "project_root": str(ProjectPaths.discover().project_root),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _inspect_data(args: argparse.Namespace) -> int:
    config = load_yaml_config(args.config)
    results = validate_database_config(config)
    for item in results:
        print(item)
    return 0


def _parse_fasta(args: argparse.Namespace) -> int:
    entries = parse_fasta_file(Path(args.fasta_path))
    print(json.dumps([entry.to_dict() for entry in entries], indent=2, ensure_ascii=False))
    return 0


def _read_msa_sequences(path: str | Path) -> list[str]:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _resolve_msa_for_build_features(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """解析 build-features 所需的 MSA 及其来源文件。"""
    metadata: dict[str, str] = {}
    if args.hhblits_db:
        a3m_output = Path(args.a3m_output) if args.a3m_output else Path(args.fasta).with_suffix(".a3m")
        run_hhblits(args.fasta, args.hhblits_db, a3m_output)
        metadata["a3m_output"] = str(a3m_output)
        return _read_msa_sequences(a3m_output), metadata
    if args.msa:
        return _read_msa_sequences(args.msa), metadata
    return [parse_fasta_file(Path(args.fasta))[0].sequence], metadata


def _build_features(args: argparse.Namespace) -> int:
    entry = parse_fasta_file(Path(args.fasta))[0]
    msa_sequences, metadata = _resolve_msa_for_build_features(args)
    if args.psiblast_db:
        pssm_output = Path(args.pssm_output) if args.pssm_output else Path(args.fasta).with_suffix(".pssm")
        run_psiblast(args.fasta, args.psiblast_db, pssm_output)
        metadata["pssm_output"] = str(pssm_output)
    sequence = entry.sequence
    features = build_feature_tensors(sequence, msa_sequences)
    if args.hhm_input:
        features["hhm_profile"] = parse_hhm_profile(args.hhm_input)
        metadata["hhm_input"] = str(args.hhm_input)
    if args.output:
        write_feature_record(
            args.output,
            features=features,
            labels={},
            metadata={"target_name": entry.header, **metadata},
        )
        ProvenanceRecord(
            command=[
                "af1",
                "build-features",
                "--fasta",
                str(args.fasta),
            ],
            config_paths=[],
            inputs={
                "fasta": str(args.fasta),
                "msa": str(args.msa),
                "hhblits_db": str(args.hhblits_db),
                "psiblast_db": str(args.psiblast_db),
                "hhm_input": str(args.hhm_input),
            },
            outputs={"features": str(args.output), **metadata},
        ).write(f"{args.output}.provenance.json")
    summary = {key: list(value.shape) for key, value in features.items() if hasattr(value, "shape")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _prepare_dataset(args: argparse.Namespace) -> int:
    entry = parse_fasta_file(Path(args.fasta))[0]
    msa_sequences = _read_msa_sequences(args.msa)
    features = build_feature_tensors(entry.sequence, msa_sequences)
    native_path = getattr(args, "native_pdb", None)
    if native_path is None:
        raise ValueError("prepare-dataset 需要提供 --native-pdb，用真实结构生成监督标签。")
    coords = load_ca_coordinates(native_path)
    if coords.shape[0] != len(entry.sequence):
        raise ValueError("native PDB 中的 CA 数量必须与目标序列长度一致。")
    distances = pairwise_distances(coords)
    dist_edges = np.linspace(2.0, 22.0, 65, dtype=np.float32)
    torsion_edges = np.linspace(-np.pi, np.pi, 37, dtype=np.float32)
    torsion_angles = pseudo_torsion_angles(coords)
    labels = {
        "distogram_bins": np.clip(np.digitize(distances, dist_edges) - 1, 0, 63).astype(np.int64),
        "background_distogram_bins": np.clip(np.digitize(distances, dist_edges) - 1, 0, 63).astype(np.int64),
        "torsion_bins": np.clip(np.digitize(torsion_angles, torsion_edges) - 1, 0, 35).astype(np.int64),
    }
    write_feature_record(
        args.output,
        features=features,
        labels=labels,
        metadata={"target_name": entry.header},
    )
    if args.manifest:
        append_sample_manifest(args.manifest, args.output, {"target_name": entry.header})
    ProvenanceRecord(
        command=[
            "af1",
            "prepare-dataset",
            "--fasta",
            str(args.fasta),
            "--msa",
            str(args.msa),
            "--native-pdb",
            str(args.native_pdb),
            "--output",
            str(args.output),
        ],
        config_paths=[],
        inputs={
            "fasta": str(args.fasta),
            "msa": str(args.msa),
            "native_pdb": str(args.native_pdb),
        },
        outputs={"sample": str(args.output), "manifest": str(args.manifest)},
    ).write(f"{args.output}.provenance.json")
    print(json.dumps({"output": args.output}, ensure_ascii=False))
    return 0


def _train(args: argparse.Namespace) -> int:
    from af1_repro.train import run_training

    metrics = run_training(args.config, device=args.device)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _validate(args: argparse.Namespace) -> int:
    from af1_repro.train import prepare_training
    artifacts = prepare_training(args.config)
    if artifacts.valid_loader is None:
        raise ValueError("当前训练配置未提供可用的验证 manifest。")
    model = artifacts.model.to(args.device)
    batch = next(iter(artifacts.valid_loader))
    from af1_repro.training.loop import validation_step

    metrics = validation_step(model, batch, device=args.device)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _infer_distogram(args: argparse.Namespace) -> int:
    import torch

    from af1_repro.datasets.features import load_feature_record
    from af1_repro.models.ensemble import average_replica_logits
    from af1_repro.models.af1_model import AF1Model, AF1ModelConfig
    from af1_repro.training.checkpoint import load_checkpoint

    record = load_feature_record(args.sample)
    residue_features = record.features["residue_features"].unsqueeze(0).float()
    checkpoint_paths = list(args.checkpoint)
    if not checkpoint_paths:
        checkpoint_paths = [""]

    distogram_replicas = []
    background_replicas = []
    torsion_replicas = []

    for checkpoint_path in checkpoint_paths:
        model = AF1Model(AF1ModelConfig(input_dim=int(record.features["residue_features"].shape[-1])))
        if checkpoint_path:
            optimizer = None
            load_checkpoint(checkpoint_path, model=model, optimizer=optimizer)
        model.eval()
        with torch.no_grad():
            outputs = model(residue_features)
        distogram_replicas.append(outputs["distogram_logits"])
        background_replicas.append(outputs["background_distogram_logits"])
        torsion_replicas.append(outputs["torsion_logits"])

    distogram_logits = average_replica_logits(distogram_replicas).squeeze(0).cpu().numpy()
    background_logits = average_replica_logits(background_replicas).squeeze(0).cpu().numpy()
    torsion_logits = average_replica_logits(torsion_replicas).squeeze(0).cpu().numpy()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        distogram_logits=distogram_logits,
        background_distogram_logits=background_logits,
        torsion_logits=torsion_logits,
    )
    rr_output = Path(args.rr_output) if args.rr_output else output_path.with_suffix(".rr")
    rr_lines = rr_lines_from_distogram_logits(distogram_logits)
    rr_output.write_text("\n".join(rr_lines) + "\n", encoding="utf-8")
    ProvenanceRecord(
        command=[
            "af1",
            "infer-distogram",
            "--sample",
            str(args.sample),
            "--output",
            str(args.output),
        ],
        config_paths=[],
        inputs={"sample": str(args.sample), "checkpoints": ",".join(checkpoint_paths)},
        outputs={"prediction": str(output_path), "rr": str(rr_output)},
    ).write(output_path.with_suffix(".provenance.json"))
    print(json.dumps({"output": str(output_path)}, ensure_ascii=False))
    return 0


def _fold(args: argparse.Namespace) -> int:
    from af1_repro.folding.export import write_ca_pdb
    from af1_repro.folding.init_structure import initialize_extended_chain
    from af1_repro.folding.optimizer import optimize_structure
    from af1_repro.folding.potential import build_pair_restraints, expected_distance_map
    from af1_repro.folding.rosetta_relax import rosetta_relax_available, run_rosetta_relax

    payload = np.load(args.prediction)
    expected = expected_distance_map(payload["distogram_logits"])
    restraints = build_pair_restraints(expected, top_k=min(256, expected.shape[0] * expected.shape[0]))
    initial = initialize_extended_chain(expected.shape[0])
    coords, history = optimize_structure(
        initial,
        restraints,
        steps=args.steps,
        restarts=args.restarts,
    )
    write_ca_pdb(args.output_pdb, coords)
    history_output = Path(args.history_output) if args.history_output else Path(args.output_pdb).with_suffix(".history.json")
    write_metrics_json(history_output, {"loss_history": history})
    relax_output = ""
    if args.rosetta_binary:
        if not rosetta_relax_available(args.rosetta_binary):
            raise FileNotFoundError("提供了 --rosetta-binary，但该路径不可用。")
        relaxed_output = (
            Path(args.relaxed_output_pdb)
            if args.relaxed_output_pdb
            else Path(args.output_pdb).with_name(f"{Path(args.output_pdb).stem}.relaxed.pdb")
        )
        run_rosetta_relax(args.rosetta_binary, args.output_pdb, relaxed_output)
        relax_output = str(relaxed_output)
    ProvenanceRecord(
        command=[
            "af1",
            "fold",
            "--prediction",
            str(args.prediction),
            "--output-pdb",
            str(args.output_pdb),
        ],
        config_paths=[],
        inputs={"prediction": str(args.prediction)},
        outputs={
            "pdb": str(args.output_pdb),
            "history": str(history_output),
            "relaxed_pdb": relax_output,
        },
        metadata={
            "steps": args.steps,
            "restarts": args.restarts,
            "rosetta_binary": str(args.rosetta_binary),
        },
    ).write(f"{args.output_pdb}.provenance.json")
    print(
        json.dumps(
            {
                "output_pdb": args.output_pdb,
                "final_loss": history[-1] if history else None,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    pred = load_ca_coordinates(args.pred)
    native = load_ca_coordinates(args.native)
    metrics = {
        "tm_score": tm_score(pred, native),
        "gdt_ts": gdt_ts(pred, native),
        "lddt": lddt(pred, native),
        "contact_precision": contact_precision(pred, native),
    }
    prefix = Path(args.output_prefix)
    write_metrics_json(prefix.with_suffix(".json"), metrics)
    write_metrics_csv(prefix.with_suffix(".csv"), metrics)
    write_metrics_markdown(prefix.with_suffix(".md"), metrics)
    ProvenanceRecord(
        command=[
            "af1",
            "evaluate",
            "--pred",
            str(args.pred),
            "--native",
            str(args.native),
            "--output-prefix",
            str(args.output_prefix),
        ],
        config_paths=[],
        inputs={"pred": str(args.pred), "native": str(args.native)},
        outputs={
            "json": str(prefix.with_suffix(".json")),
            "csv": str(prefix.with_suffix(".csv")),
            "markdown": str(prefix.with_suffix(".md")),
        },
    ).write(prefix.with_suffix(".provenance.json"))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_pipeline(args: argparse.Namespace) -> int:
    """串联当前仓库的最小真实主流程。"""
    workdir = Path(args.workdir)
    datasets_dir = workdir / "datasets"
    manifests_dir = workdir / "manifests"
    checkpoints_dir = workdir / "checkpoints"
    inference_dir = workdir / "inference"
    folded_dir = workdir / "folded"
    evaluation_dir = workdir / "evaluation"
    for directory in [
        datasets_dir,
        manifests_dir,
        checkpoints_dir,
        inference_dir,
        folded_dir,
        evaluation_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    sample_path = datasets_dir / "sample.npz"
    manifest_path = manifests_dir / "train.yaml"
    config_path = workdir / "training.yaml"
    prediction_path = inference_dir / "prediction.npz"
    rr_path = inference_dir / "prediction.rr"
    pdb_path = folded_dir / "prediction.pdb"
    history_path = folded_dir / "prediction.history.json"
    report_prefix = evaluation_dir / "report"

    _prepare_dataset(
        argparse.Namespace(
            fasta=args.fasta,
            msa=args.msa,
            native_pdb=args.native_pdb,
            output=str(sample_path),
            manifest=str(manifest_path),
        )
    )

    config_payload = {
        "dataset": {
            "train_manifest": str(manifest_path),
            "valid_manifest": str(manifest_path),
        },
        "training": {
            "batch_size": 1,
            "epochs": args.epochs,
            "learning_rate": 0.001,
            "num_workers": 0,
            "output_dir": str(checkpoints_dir),
        },
    }
    config_path.write_text(
        yaml.safe_dump(config_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    _train(argparse.Namespace(config=str(config_path), device=args.device))
    checkpoint_path = checkpoints_dir / "last.pt"
    _infer_distogram(
        argparse.Namespace(
            sample=str(sample_path),
            checkpoint=[str(checkpoint_path)],
            output=str(prediction_path),
            rr_output=str(rr_path),
        )
    )
    _fold(
        argparse.Namespace(
            prediction=str(prediction_path),
            output_pdb=str(pdb_path),
            history_output=str(history_path),
            steps=200,
            restarts=3,
            rosetta_binary="",
            relaxed_output_pdb="",
        )
    )
    _evaluate(
        argparse.Namespace(
            pred=str(pdb_path),
            native=str(args.native_pdb),
            output_prefix=str(report_prefix),
        )
    )

    print(
        json.dumps(
            {
                "workdir": str(workdir),
                "sample": str(sample_path),
                "manifest": str(manifest_path),
                "config": str(config_path),
                "checkpoint": str(checkpoint_path),
                "prediction": str(prediction_path),
                "rr": str(rr_path),
                "pdb": str(pdb_path),
                "history": str(history_path),
                "evaluation_prefix": str(report_prefix),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler: CommandHandler = args.handler
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
