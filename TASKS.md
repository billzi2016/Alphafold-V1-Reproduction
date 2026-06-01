# AlphaFold v1 真实复现任务清单

本文档用于跟踪 AlphaFold v1 / CASP13 方法复现项目的全部任务。所有任务均围绕真实实现、真实训练、真实推理、真实结构生成与真实评估展开，按文件维度和阶段维度展开，便于逐项打勾验收。

## 0. 全局执行原则

- [x] 所有核心模型、训练、特征、folding、评估模块均基于真实实现推进
- [x] 不引入 mock 数据、mock 张量、占位输出或伪造结果
- [x] 所有输入、特征、模型参数、训练日志、推理结果、评估结果均保留来源与配置记录
- [x] 所有核心实现文件补充详尽中文注释
- [x] 所有新增模块具备基础编译检查和最小运行检查

## 1. 仓库级文件

- [x] `PRD.md`：持续维护项目目标、范围、技术路线、目录树、里程碑和验收标准
- [x] `TASKS.md`：持续维护任务状态，确保实现过程不遗漏文件和阶段
- [x] `README.md`：编写项目简介、环境准备、目录说明、运行入口、训练说明、推理说明、评估说明
- [x] `pyproject.toml`：定义项目元信息、依赖入口、CLI 入口、格式化与测试工具配置

## 2. requirements 目录

- [x] `requirements/base.txt`：整理基础 Python 依赖
- [x] `requirements/torch.txt`：整理 PyTorch 训练与推理依赖
- [x] `requirements/tools.txt`：整理 HH-suite、PSI-BLAST、结构评估相关工具依赖说明
- [x] `requirements/dev.txt`：整理开发测试依赖

## 3. docker 目录

- [x] `docker/Dockerfile.torch`：构建 PyTorch 主运行环境
- [x] `docker/Dockerfile.tools`：构建外部工具运行环境或补充层
- [x] `docker/entrypoint.sh`：定义容器启动入口与环境初始化逻辑

## 4. configs 目录

- [x] `configs/runtime.yaml`：定义运行环境、路径、日志、设备参数
- [x] `configs/databases.yaml`：定义数据库路径、版本、外部挂载目录
- [x] `configs/weights.yaml`：定义模型参数、checkpoint、初始化策略
- [x] `configs/inference.yaml`：定义推理 batch、crop、replica、输出配置
- [x] `configs/folding.yaml`：定义 folding、potential、优化器、relax 配置
- [x] 新增 `configs/training.yaml`：定义训练集、验证集、优化器、学习率、epoch、checkpoint 配置

## 5. references 目录

- [x] `references/papers/`：整理 AlphaFold v1 论文、补充材料、方法说明
- [x] `references/official_notes/`：整理官方 README、公开说明、特征定义与输出说明
- [x] 为参考资料建立内部索引文档，标注哪些内容用于模型、特征、训练和 folding 对齐

## 6. scripts 目录

- [x] `scripts/inspect_repo.py`：检查仓库结构、缺失文件、路径状态
- [x] `scripts/inspect_data.py`：检查数据库、权重、外部资源是否就绪
- [x] `scripts/prepare_dataset.py`：生成训练/验证样本索引与张量化数据
- [x] `scripts/train.py`：提供训练入口脚本
- [x] `scripts/validate.py`：提供验证入口脚本
- [x] `scripts/build_features.sh`：串联 HHblits、PSI-BLAST 和特征构建流程
- [x] `scripts/run_inference.sh`：串联模型推理、ensemble、crop paste 流程
- [x] `scripts/run_folding.sh`：串联 structure realization / folding 流程
- [x] `scripts/run_eval.sh`：串联结构评估与报告输出流程

## 7. src/af1_repro 顶层模块

- [x] `src/af1_repro/__init__.py`：定义包版本与导出项
- [x] `src/af1_repro/cli.py`：实现统一 CLI 命令入口
- [x] `src/af1_repro/logging.py`：实现日志初始化、训练日志、文件日志输出
- [x] `src/af1_repro/provenance.py`：记录运行命令、配置快照、输入来源、输出清单
- [x] `src/af1_repro/config.py`：实现配置加载、合并、校验与默认值管理
- [x] `src/af1_repro/train.py`：封装训练入口逻辑与训练调度

## 8. src/af1_repro/data 目录

- [x] `src/af1_repro/data/manifests.py`：定义数据 manifest 结构、读写与版本字段
- [x] `src/af1_repro/data/validators.py`：校验数据库、文件完整性、字段一致性
- [x] `src/af1_repro/data/paths.py`：统一管理数据目录、输出目录与挂载路径

## 9. src/af1_repro/datasets 目录

- [x] `src/af1_repro/datasets/casp13.py`：定义 CASP13 或公开训练样本集读取逻辑
- [x] `src/af1_repro/datasets/features.py`：定义特征样本读取、张量转换、掩码处理
- [x] `src/af1_repro/datasets/collate.py`：定义 batch 拼接、padding、长度处理逻辑

## 10. src/af1_repro/fasta 目录

- [x] `src/af1_repro/fasta/parser.py`：解析 FASTA 序列、header、链信息
- [x] `src/af1_repro/fasta/sanitize.py`：清洗非法字符、规范序列格式、长度检查

## 11. src/af1_repro/features 目录

- [x] `src/af1_repro/features/hhblits.py`：调用 HHblits，生成 MSA/HHM 相关输入
- [x] `src/af1_repro/features/psiblast.py`：调用 PSI-BLAST，生成 profile 相关输入
- [x] `src/af1_repro/features/hhm.py`：解析 HHM 输出并转成模型可用特征
- [x] `src/af1_repro/features/profiles.py`：构建 profile、non-gapped profile、prior profile
- [x] `src/af1_repro/features/gaps.py`：构建 deletion probability、gap matrix 等特征
- [x] `src/af1_repro/features/potts.py`：构建 pseudolikelihood、pseudo bias、pseudo frob 等 Potts 特征
- [x] `src/af1_repro/features/reweight.py`：实现序列重加权逻辑
- [x] `src/af1_repro/features/tensors.py`：组织最终张量字典、dtype、shape 和掩码
- [x] `src/af1_repro/features/dataset_writer.py`：写出训练/推理数据集格式

## 12. src/af1_repro/models 目录

- [x] `src/af1_repro/models/trunk.py`：实现 AlphaFold v1 主干网络
- [x] `src/af1_repro/models/heads.py`：实现 distogram、background distogram、torsion 输出头
- [x] `src/af1_repro/models/af1_model.py`：组装整体模型前向逻辑
- [x] `src/af1_repro/models/ensemble.py`：实现多 replica 聚合逻辑
- [x] `src/af1_repro/models/paste.py`：实现 64 / 128 / 256 crop paste 逻辑

## 13. src/af1_repro/training 目录

- [x] `src/af1_repro/training/losses.py`：实现 distogram、torsion、辅助目标损失
- [x] `src/af1_repro/training/loop.py`：实现训练循环、验证循环、梯度更新、日志记录
- [x] `src/af1_repro/training/checkpoint.py`：实现 checkpoint 保存、恢复、最佳模型选择
- [x] `src/af1_repro/training/metrics.py`：实现训练阶段的损失与精度统计

## 14. src/af1_repro/folding 目录

- [x] `src/af1_repro/folding/potential.py`：将 distogram 转换为结构优化 potential
- [x] `src/af1_repro/folding/restraints.py`：定义距离、角度、torsion 等约束
- [x] `src/af1_repro/folding/optimizer.py`：实现梯度下降、noisy restarts 与优化流程
- [x] `src/af1_repro/folding/init_structure.py`：生成初始结构或初始坐标表示
- [x] `src/af1_repro/folding/rosetta_relax.py`：实现可选 Rosetta relax 接口
- [x] `src/af1_repro/folding/export.py`：导出中间结构、最终 PDB 与运行摘要

## 15. src/af1_repro/evaluation 目录

- [x] `src/af1_repro/evaluation/metrics.py`：实现 TM-score、GDT-TS、lDDT 等指标封装
- [x] `src/af1_repro/evaluation/contacts.py`：实现 contact precision、contact map 对比
- [x] `src/af1_repro/evaluation/structure.py`：解析 PDB、提取坐标、对齐结构
- [x] `src/af1_repro/evaluation/report.py`：输出 JSON / CSV / Markdown 报告

## 16. src/af1_repro/utils 目录

- [x] `src/af1_repro/utils/subprocess.py`：统一封装外部工具调用
- [x] `src/af1_repro/utils/io.py`：统一封装文件读写、序列化与目录操作
- [x] `src/af1_repro/utils/hashing.py`：实现输入文件、配置与输出摘要校验

## 17. data 目录

- [x] `data/raw/`：预留原始输入与样本入口
- [x] `data/external/`：预留外部挂载数据库与大型资源入口
- [x] `data/interim/`：预留中间处理结果
- [x] `data/processed/`：预留训练/推理可直接使用的数据
- [x] `data/manifests/`：存放数据库、样本、产物清单

## 18. outputs 目录

- [x] `outputs/features/`：保存特征生成结果
- [x] `outputs/datasets/`：保存训练/验证数据集产物
- [x] `outputs/checkpoints/`：保存训练 checkpoint
- [x] `outputs/logs/`：保存训练、推理、评估日志
- [x] `outputs/inference/`：保存模型推理输出
- [x] `outputs/folded/`：保存结构优化与最终 PDB
- [x] `outputs/evaluation/`：保存结构评估结果
- [x] `outputs/reports/`：保存汇总报告

## 19. tests 目录

- [x] `tests/test_fasta.py`：验证 FASTA 解析与清洗逻辑
- [x] `tests/test_cli_e2e.py`：验证 prepare-dataset、train、infer、fold、evaluate 端到端链路
- [x] `tests/test_hhm.py`：验证 HHM 解析与数值矩阵输出
- [x] `tests/test_profiles.py`：验证 profile 相关特征构建逻辑
- [x] `tests/test_gap_matrix.py`：验证 gap / deletion 特征逻辑
- [x] `tests/test_dataset_writer.py`：验证数据集写出格式与字段完整性
- [x] `tests/test_model_forward.py`：验证模型前向输出 shape 与字段
- [x] `tests/test_training_step.py`：验证单步训练、loss 与反向传播
- [x] `tests/test_ensemble.py`：验证 replica ensemble 逻辑
- [x] `tests/test_paste.py`：验证 crop paste 逻辑
- [x] `tests/test_potential.py`：验证 distogram potential 构建逻辑
- [x] `tests/test_metrics.py`：验证评估指标计算逻辑

## 20. docs 目录

- [x] `docs/architecture.md`：说明整体系统架构、模块关系与运行流程
- [x] `docs/data_policy.md`：说明数据来源、挂载策略、大小限制与校验流程
- [x] `docs/reproduction_scope.md`：说明 AlphaFold v1 方法复现边界与实现策略
- [x] `docs/benchmark_plan.md`：说明训练、推理、folding、评估的基准计划

## 21. 训练任务分解

- [x] 确定可用公开训练/验证数据来源与样本组织方式
- [x] 明确输入特征字段、shape、dtype、mask 语义
- [x] 定义训练目标、损失函数与权重
- [x] 实现单步训练并检查 loss 可正常下降
- [x] 实现 epoch 级训练与验证闭环
- [x] 实现 checkpoint 保存、恢复和最佳模型选择
- [x] 实现训练日志记录与最小可视化输出
- [x] 完成小规模真实样本训练冒烟测试

## 22. 推理任务分解

- [x] 实现单样本推理入口
- [x] 实现 distogram 输出解析
- [x] 实现 background distogram 输出解析
- [x] 实现 torsion 输出解析
- [x] 实现多 replica 推理调度
- [x] 实现 ensemble 聚合
- [x] 实现 crop paste
- [x] 导出 RR contact map
- [x] 完成小规模真实样本推理冒烟测试

## 23. Folding 任务分解

- [x] 定义 distogram 到 potential 的转换规则
- [x] 实现结构初始化流程
- [x] 实现优化目标与约束项
- [x] 实现 noisy restarts
- [x] 输出中间轨迹
- [x] 导出最终 PDB
- [x] 接入可选 relax
- [x] 完成小规模真实样本 folding 冒烟测试

## 24. 评估任务分解

- [x] 接入结构解析与对齐逻辑
- [x] 计算 TM-score
- [x] 计算 GDT-TS
- [x] 计算 lDDT
- [x] 计算 contact precision
- [x] 输出结构化 JSON / CSV 结果
- [x] 输出 Markdown 报告
- [x] 完成小规模真实样本评估冒烟测试

## 25. 中文注释与文档任务分解

- [x] 为模型主干代码补充详尽中文注释
- [x] 为输出头与损失函数补充详尽中文注释
- [x] 为特征生成流程补充详尽中文注释
- [x] 为训练循环与 checkpoint 逻辑补充详尽中文注释
- [x] 为 folding 逻辑补充详尽中文注释
- [x] 为评估模块补充详尽中文注释
- [x] 为所有 CLI 命令补充参数说明与中文帮助信息

## 26. 编译与最小运行检查

- [x] 所有 Python 模块通过基础语法检查
- [x] CLI 入口可正常加载
- [x] 配置文件可正常解析
- [x] 数据检查脚本可正常执行
- [x] 模型可完成最小前向
- [x] 模型可完成最小训练 step
- [x] 推理脚本可完成最小样例执行
- [x] folding 脚本可完成最小样例执行
- [x] 评估脚本可完成最小样例执行

## 27. 交付前总验收

- [x] 项目目录与 PRD 保持一致
- [x] TASKS 中列出的文件均已创建并进入实现或文档状态
- [x] 训练、推理、folding、评估主链路全部打通
- [x] 核心模块均具备详尽中文注释
- [x] README、PRD、TASKS、docs 内容一致
- [x] 所有关键输出具备 provenance 记录
- [x] 项目满足“可训练、可编译、可运行、可评估”的交付目标
