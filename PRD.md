# AlphaFold v1 真实复现项目 PRD

## 1. 项目名称

AlphaFold v1 (CASP13) Real Reproduction

## 2. 项目定位

本项目面向 AlphaFold v1 / CASP13 方法的真实复现，建设一个基于现代 PyTorch 工具链的工程化仓库。项目覆盖从蛋白序列输入、特征生成、模型训练、distogram / torsion 推理、结构优化到评估输出的完整链路，并以真实数据资源、真实训练流程和可追踪实验记录作为实现基础。

项目完成后，应形成一套结构清晰、边界明确、能够完成训练、通过编译检查并稳定运行的 AlphaFold v1 方法复现实现。

## 3. 项目目标

本项目的核心目标如下：

1. 聚焦 AlphaFold v1 / CASP13 方法复现，统一采用该代方法的模型设定、特征体系、训练策略和结构生成流程。
2. 建立完整的真实训练与推理链路，使所有结果均由实际执行流程生成，并具备来源、版本、路径和命令记录。
3. 同时支持两类使用场景：
   - 基于公开数据与论文定义的训练 / 验证实验。
   - 基于任意 FASTA 输入的真实特征生成、推理与结构预测。
4. 提供规范的工程目录、配置系统、命令入口、数据管理、训练检查和评估报告，支撑后续持续迭代。
5. 采用 PyTorch 作为核心深度学习框架，确保项目具备现代工程可维护性、可训练性和可扩展性。

## 4. 复现范围与声明

本项目采用“真实复现、边界清晰、实现可运行”的原则，围绕 AlphaFold v1 公开论文、公开说明和可验证方法细节构建实现。

### 4.1 可交付复现内容

1. 基于 AlphaFold v1 论文、官方公开说明与可验证实现线索，在 PyTorch 中重建 AlphaFold v1 的核心模型与训练流程。
2. 基于论文公开信息重建适用于 AlphaFold v1 的 feature generation pipeline。
3. 实现 distogram / background distogram / torsion 预测头、多 replica 机制与 crop paste 逻辑。
4. 基于论文公开的方法，实现由预测 distogram 构造 potential，并完成 structure realization / folding optimization。
5. 在公开结构数据上执行真实训练、真实推理与真实评估，输出 TM-score、GDT-TS、lDDT、contact precision 等指标。

### 4.2 复现边界说明

1. 项目以 AlphaFold v1 方法复现为目标，形成可训练、可推理、可评估的现代工程实现。
2. 项目文档将明确区分“公开资料直接定义的部分”和“依据论文与公开说明工程化重建的部分”，确保实现路径透明可审计。
3. 项目聚焦 AlphaFold v1 / CASP13 方法本身，不将其他代际模型作为核心预测实现。

## 5. 实现原则

### 5.1 真实运行原则

1. 所有训练结果、预测结果、特征文件、评估结果和结构文件均通过真实执行流程生成。
2. 所有中间产物均保留可追踪信息，包括输入来源、模型参数、数据库版本、运行参数和输出路径。
3. 项目在工程设计上优先保证复现真实性、可解释性与可核查性。

### 5.2 数据管理原则

1. 项目支持真实数据库和真实权重接入，并提供清晰的数据目录规范与资源检查流程。
2. 对于单个下载对象超过 `10GB` 的资源，项目采用“外部路径挂载 + 配置声明 + 完整校验”的方式接入。
3. 对于体积适中的权重、测试样例和辅助资源，项目提供标准化接入与校验流程。

### 5.3 工程实现原则

1. 项目采用 PyTorch、容器化环境和标准化配置体系，构建现代可维护工程。
2. 项目提供统一 CLI 入口，覆盖检查、训练、特征构建、推理、folding 和评估流程。
3. 项目通过模块化目录结构组织数据、模型、训练、特征、folding、评估和文档内容。
4. 核心实现代码采用详尽中文注释，重点解释模型结构、张量形状、特征含义、训练逻辑、结构优化流程和关键工程决策。

## 6. 项目范围

### 6.1 V1 交付范围

1. 项目脚手架、配置系统、CLI、日志系统。
2. AlphaFold v1 核心架构的 PyTorch 实现。
3. 训练配置、checkpoint 管理与参数校验。
4. FASTA 输入解析。
5. HHblits 特征生成。
6. PSI-BLAST 特征生成。
7. HHM / profile / deletion / gap / pseudolikelihood 等特征构建。
8. PyTorch Dataset / DataLoader 构建。
9. Distogram / background distogram / torsion 推理。
10. Replica ensemble。
11. 64 / 128 / 256 crop paste。
12. RR contact map 导出。
13. 基于 distogram potential 的结构优化模块。
14. 可选 Rosetta relax 接口。
15. 训练脚本、验证脚本与基准样例。
16. 评估脚本与标准报告。
17. 全流程 provenance 记录。
18. 面向核心模块的详尽中文注释与实现说明。

### 6.2 当前阶段聚焦范围

1. AlphaFold v1 / CASP13 单体蛋白复现。
2. 真实特征生成、真实训练与真实推理闭环。
3. 真实 3D 结构输出、训练检查点管理与标准评估报告。

## 7. 关键事实与资源约束

### 7.1 官方公开资源事实

1. 官方 `alphafold_casp13` 对应的是 AlphaFold 1。
2. 官方公开资料可以为方法复现提供结构定义、特征线索和输出形式参考。
3. 官方 CASP13 数据包 `casp13_data.zip` 体积约 `43.5 GB`，项目按大文件策略采用外部挂载方式接入。
4. 项目优先围绕方法复现构建 PyTorch 实现，不以复刻原始 TensorFlow 工程为目标。
5. 官方资料中涉及的数据版本包括：
   - `PDB 2018-03-15`
   - `CATH 2018-03-16`
   - `Uniclust30 2017-10`
   - `PSI-BLAST nr 2017-12-15`

### 7.2 工具链要求

1. Python 运行时采用现代 PyTorch 生态。
2. 真实特征生成依赖以下工具链：
   - HHblits / HH-suite
   - PSI-BLAST
   - Pseudolikelihood / Potts feature 计算工具
   - 可选 Rosetta
3. 模型训练、验证与推理统一基于 PyTorch 实现。
4. 项目优先通过容器封装上述依赖，保证运行环境稳定。

## 8. 输入与输出

### 8.1 输入

1. 单条蛋白序列 FASTA。
2. 可选目标名称。
3. 可选 ground-truth PDB，用于评估。
4. 数据库根目录配置。
5. 权重目录配置。
6. 运行模式：
   - `official-casp13`
   - `arbitrary-sequence`

### 8.2 输出

1. 规范化特征目录。
2. 训练数据清单与张量化样本文件。
3. Distogram replica 输出。
4. Background distogram replica 输出。
5. Torsion replica 输出。
6. Ensemble distogram。
7. Pasted distogram。
8. RR contact map。
9. 训练 checkpoint 与日志。
10. 结构优化轨迹。
11. 最终 PDB 结构。
12. 评估结果 JSON / CSV / Markdown。
13. Provenance manifest。

## 9. 功能需求

### 9.1 数据检查

系统应支持：

1. 检查数据库路径是否存在。
2. 检查大文件资源是否齐备。
3. 检查外部资源版本是否符合预期。
4. 对超过 `10GB` 的资源给出挂载说明、路径校验和使用提示。

### 9.2 特征生成

系统应实现真实 feature pipeline，至少覆盖 AlphaFold v1 方法所需核心特征：

1. `aatype`
2. `deletion_probability`
3. `gap_matrix`
4. `hmm_profile`
5. `non_gapped_profile`
6. `num_alignments`
7. `profile_with_prior`
8. `profile_with_prior_without_gaps`
9. `pseudo_bias`
10. `pseudo_frob`
11. `pseudolikelihood`
12. `residue_index`
13. `reweighted_profile`
14. `seq_length`
15. `sequence`

### 9.3 训练

系统应实现：

1. 基于 PyTorch 的模型定义、损失函数与训练循环。
2. 训练集 / 验证集切分与批处理加载。
3. Checkpoint 保存、恢复与最佳模型管理。
4. 训练日志、指标记录与编译级健康检查。
5. 单卡优先、可扩展到多卡的训练入口。

### 9.4 推理

系统应实现：

1. 4 个 distogram replicas。
2. 4 个 background distogram replicas。
3. 1 个 torsion replica。
4. 多 replica averaging。
5. 多 crop paste。
6. 最终 distogram 与 RR 文件导出。

### 9.5 结构优化

系统应实现与论文方法一致的 structure realization 模块：

1. 将 distogram 转为可优化的 potential。
2. 支持梯度下降与 noisy restarts。
3. 支持 torsion 约束接入。
4. 输出优化过程中的中间结构。
5. 支持可选 Rosetta relax 后处理。
6. 产出真实 3D 结构文件。

### 9.6 评估

系统应支持：

1. TM-score
2. GDT-TS
3. lDDT
4. Contact precision
5. 运行时间与资源占用统计
6. Markdown 格式评估报告输出

## 10. CLI 设计

项目应提供统一命令入口，例如：

1. `af1 inspect-env`
2. `af1 inspect-data`
3. `af1 train --config ...`
4. `af1 validate --config ...`
5. `af1 build-features --fasta ...`
6. `af1 prepare-dataset --features ...`
7. `af1 infer-distogram --target ...`
8. `af1 fold --distogram ...`
9. `af1 evaluate --pred ... --native ...`
10. `af1 run --fasta ... --mode arbitrary-sequence`

## 11. 目录树设计

```text
.
├── PRD.md
├── README.md
├── pyproject.toml
├── requirements
│   ├── base.txt
│   ├── torch.txt
│   ├── tools.txt
│   └── dev.txt
├── docker
│   ├── Dockerfile.torch
│   ├── Dockerfile.tools
│   └── entrypoint.sh
├── configs
│   ├── runtime.yaml
│   ├── databases.yaml
│   ├── weights.yaml
│   ├── inference.yaml
│   └── folding.yaml
├── references
│   ├── papers
│   └── official_notes
├── scripts
│   ├── inspect_repo.py
│   ├── inspect_data.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── validate.py
│   ├── build_features.sh
│   ├── run_inference.sh
│   ├── run_folding.sh
│   └── run_eval.sh
├── src
│   └── af1_repro
│       ├── __init__.py
│       ├── cli.py
│       ├── logging.py
│       ├── provenance.py
│       ├── config.py
│       ├── train.py
│       ├── data
│       │   ├── manifests.py
│       │   ├── validators.py
│       │   └── paths.py
│       ├── datasets
│       │   ├── casp13.py
│       │   ├── features.py
│       │   └── collate.py
│       ├── fasta
│       │   ├── parser.py
│       │   └── sanitize.py
│       ├── features
│       │   ├── hhblits.py
│       │   ├── psiblast.py
│       │   ├── hhm.py
│       │   ├── profiles.py
│       │   ├── gaps.py
│       │   ├── potts.py
│       │   ├── reweight.py
│       │   ├── tensors.py
│       │   └── dataset_writer.py
│       ├── models
│       │   ├── trunk.py
│       │   ├── heads.py
│       │   ├── af1_model.py
│       │   ├── ensemble.py
│       │   └── paste.py
│       ├── training
│       │   ├── losses.py
│       │   ├── loop.py
│       │   ├── checkpoint.py
│       │   └── metrics.py
│       ├── folding
│       │   ├── potential.py
│       │   ├── restraints.py
│       │   ├── optimizer.py
│       │   ├── init_structure.py
│       │   ├── rosetta_relax.py
│       │   └── export.py
│       ├── evaluation
│       │   ├── metrics.py
│       │   ├── contacts.py
│       │   ├── structure.py
│       │   └── report.py
│       └── utils
│           ├── subprocess.py
│           ├── io.py
│           └── hashing.py
├── data
│   ├── raw
│   ├── external
│   ├── interim
│   ├── processed
│   └── manifests
├── outputs
│   ├── features
│   ├── datasets
│   ├── checkpoints
│   ├── logs
│   ├── inference
│   ├── folded
│   ├── evaluation
│   └── reports
├── tests
│   ├── test_fasta.py
│   ├── test_profiles.py
│   ├── test_gap_matrix.py
│   ├── test_dataset_writer.py
│   ├── test_model_forward.py
│   ├── test_training_step.py
│   ├── test_ensemble.py
│   ├── test_paste.py
│   ├── test_potential.py
│   └── test_metrics.py
└── docs
    ├── architecture.md
    ├── data_policy.md
    ├── reproduction_scope.md
    └── benchmark_plan.md
```

## 12. 数据目录规范

### 12.1 外部挂载资源

以下资源体积较大，项目采用外部路径挂载与配置接入方式：

1. 官方 `casp13_data.zip`
2. Uniclust30 数据库快照
3. PSI-BLAST nr 数据库快照
4. 其他超大模板或序列数据库

### 12.2 标准下载资源

以下资源适合纳入项目标准下载与校验流程：

1. 小型测试 FASTA
2. 小型公开 ground-truth PDB 样本
3. 许可证文本和 manifest 文件
4. 训练配置模板与校验样例

## 13. 里程碑

### M0: 项目初始化

1. 建立仓库目录树。
2. 建立 PRD、README、配置文件。
3. 建立容器和 CLI 骨架。

### M1: 架构复现与编译打通

1. 接入官方 `alphafold_casp13` 代码。
2. 完成 AlphaFold v1 核心架构的 PyTorch 实现。
3. 跑通模型前向、loss 计算与单步训练。
4. 验证 distogram / background / torsion 输出张量格式。

### M2: 特征与数据集复现

1. 实现 HHblits / PSI-BLAST 调度。
2. 实现 needed features。
3. 生成可供 PyTorch 训练与推理使用的数据集格式。
4. 在小规模真实样本上验证 shape、dtype、字段完整性。

### M3: 训练与推理复现

1. 跑通训练循环、checkpoint、验证流程。
2. 跑通多 replica 推理。
3. 验证 ensemble 与 crop paste 输出格式。
4. 输出标准化预测产物。

### M4: 结构优化复现

1. 基于 distogram potential 实现 folding。
2. 增加 noisy restarts。
3. 输出最终 3D 结构。
4. 接入可选 Rosetta relax。

### M5: 评估与报告

1. 建立 benchmark target 列表。
2. 输出 TM-score / GDT-TS / lDDT。
3. 生成标准化 Markdown 报告。
4. 记录时间、显存、CPU、磁盘使用量。

## 14. 验收标准

项目完成时应达到以下结果：

1. 输入真实 FASTA 后，系统能够生成完整真实特征。
2. 项目代码能够通过基础编译检查、依赖解析和最小前向验证。
3. 系统能够运行 AlphaFold v1 方法对应的 PyTorch 训练流程，并生成 checkpoint 与训练日志。
4. 系统能够运行真实推理，生成 distogram、RR 和 torsion 输出。
5. 系统能够基于推理结果继续生成真实 3D 结构文件。
6. 系统能够对公开结构样本输出标准评估指标。
7. 任意结果均可追溯到具体命令、配置、参数和数据库路径。
8. 仓库形成完整、真实、可核查的 AlphaFold v1 方法复现链路。
9. 核心代码模块具备详尽中文注释，能够支撑阅读、审查和后续维护。

## 15. 风险与应对

1. Feature generation 未完整开源。
   应对方式：依据官方 README 与论文信息重建特征流程，并通过字段、shape、dtype 和样本级测试进行校验。

2. 超大数据库不适合默认下载。
   应对方式：采用外部挂载、manifest 校验、路径配置和资源检查脚本管理大文件资源。

3. AlphaFold v1 原始公开实现与现代 PyTorch 工程之间存在映射差异。
   应对方式：以论文方法、输入特征、输出定义和训练目标为约束，逐层对齐模型实现与张量形状。

4. Rosetta 存在许可证与部署复杂度。
   应对方式：将 Rosetta relax 设计为可选模块，保证基础复现链路可独立运行。

## 16. 最终交付

最终交付物包括：

1. 可训练、可推理、可评估的代码仓库。
2. AlphaFold v1 真实复现文档。
3. 真实数据接入说明与训练配置说明。
4. 标准化命令入口。
5. 至少一套公开样本的训练、推理与评估报告。
6. 清晰、准确、可审计的复现范围说明。
