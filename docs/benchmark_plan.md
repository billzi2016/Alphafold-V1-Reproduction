# 基准计划

## 训练基准

1. 使用公开可获得的单链蛋白结构样本构建训练/验证集，优先采用按链拆分的 PDB 蛋白结构样本。
2. 通过 `prepare-dataset` 从 `FASTA + MSA + native PDB` 生成单样本 `.npz`，再写入 `train.yaml` / `valid.yaml` manifest。
3. 训练集与验证集统一采用 `samples:` 清单组织，每条记录至少包含 `path` 与 `target_name`。
4. 先进行小规模样本冒烟训练，验证 loss 与 checkpoint 主链路。
5. 再扩展到更大规模样本，观察 distogram 与 torsion 目标的收敛情况。

## 推理基准

1. 验证单样本 `infer-distogram --sample ... --checkpoint ... --output ...`
2. 验证重复传入 `--checkpoint` 时的多 replica 聚合行为
3. 验证 `ensemble` 和 `crop paste` 输出形状
4. 检查 `.npz`、`.rr` 和 provenance 输出文件

## Folding 基准

1. 使用 `fold --prediction ... --output-pdb ... --history-output ...`
2. 使用 distogram 预测结果构造 restraint
3. 运行多次 restart 并记录最优 loss
4. 导出最终 PDB 并用于下游评估

## 评估基准

1. TM-score
2. GDT-TS
3. lDDT
4. Contact precision

## 逐阶段验收

1. 能生成真实特征
2. 能完成最小训练
3. 能完成最小推理
4. 能完成结构导出
5. 能输出标准评估报告

## 当前命令约束

1. `prepare-dataset` 依赖真实 `native PDB` 生成监督标签
2. `train` / `validate` 依赖 manifest 形式的数据清单
3. `infer-distogram` 的 `--checkpoint` 可以传多个
4. `run` 已实现为一体化主流程入口，适合最小端到端演示
