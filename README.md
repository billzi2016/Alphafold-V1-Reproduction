# AlphaFold v1 Reproduction

本项目用于复现 AlphaFold v1 / CASP13 方法，目标是提供一个基于 PyTorch 的现代工程实现，覆盖特征构建、模型训练、推理、结构优化与评估的完整链路。

## 当前状态

当前仓库已建立基础工程骨架，包含：

- 项目配置与依赖管理
- CLI 入口
- 日志与 provenance 记录
- FASTA 解析与清洗
- 数据路径与资源检查
- 特征张量构建
- 最小可训练 PyTorch 闭环
- Distogram 推理、RR 导出、folding 与评估主链路

后续将继续补齐或增强：

- 更接近论文版本的网络结构
- 更完整的外部工具链接入
- 更细粒度的 benchmark 与数据流程

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -r requirements/torch.txt
pip install -r requirements/dev.txt
pip install -e .
```

## 常用命令

```bash
af1 inspect-env
af1 inspect-data --config configs/databases.yaml
af1 parse-fasta path/to/example.fasta
af1 build-features --fasta path/to/target.fasta --msa path/to/target.msa
af1 prepare-dataset --fasta path/to/target.fasta --msa path/to/target.msa --native-pdb path/to/native.pdb --output outputs/datasets/sample.npz --manifest data/manifests/train.yaml
af1 train --config configs/training.yaml --device cpu
af1 validate --config configs/training.yaml --device cpu
af1 infer-distogram --sample outputs/datasets/sample.npz --checkpoint outputs/checkpoints/last.pt --checkpoint outputs/checkpoints/replica2.pt --output outputs/inference/sample_pred.npz --rr-output outputs/inference/sample_pred.rr
af1 fold --prediction outputs/inference/sample_pred.npz --output-pdb outputs/folded/sample_pred.pdb --history-output outputs/folded/sample_pred.history.json --steps 200 --restarts 3
af1 evaluate --pred outputs/folded/sample_pred.pdb --native path/to/native.pdb --output-prefix outputs/evaluation/sample
```

其中：

- `infer-distogram` 的 `--checkpoint` 可以重复传入，用于多 replica 聚合推理
- `prepare-dataset` 当前要求显式提供 `--native-pdb`，用真实结构生成监督标签
- `run` 子命令已经实现，会串联 `prepare-dataset -> train -> infer-distogram -> fold -> evaluate`

## 目录说明

- `configs/`：运行、训练、推理、folding 配置
- `docker/`：容器环境
- `scripts/`：批处理与入口脚本
- `src/af1_repro/`：核心源码
- `tests/`：测试
- `data/`：输入与中间数据目录
- `outputs/`：训练、推理、folding、评估产物目录

## 原则

- 使用真实方法复现，不引入伪造结果
- 代码中的核心逻辑采用详尽中文注释
- 对外部数据库采用显式配置与校验
