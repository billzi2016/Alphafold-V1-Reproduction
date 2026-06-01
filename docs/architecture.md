# 架构说明

## 总体链路

项目当前按以下主链路组织：

1. `FASTA + MSA + native PDB`
2. `features/*` 生成 profile、gap、Potts、residue feature 张量
3. `dataset_writer.py` 写出训练/推理样本
4. `datasets/*` 读取样本并拼接 batch
5. `models/*` 执行 AF1 风格主干与多头预测
6. `training/*` 完成训练、验证、checkpoint
7. `folding/*` 把 distogram 预测转成距离约束并优化三维坐标
8. `evaluation/*` 对预测结构进行标准评估并输出报告

## 模块边界

- `features`：负责从序列比对与真实结构中生成模型输入和监督标签
- `models`：负责残基级与 pair 级表征，以及 distogram / torsion 输出
- `training`：负责 loss、训练循环、验证循环、checkpoint
- `folding`：负责把 distogram 结果转成结构约束并生成 PDB
- `evaluation`：负责 TM-score、GDT-TS、lDDT、contact precision 与报告

## 当前实现状态

当前仓库已经具备：

- 最小可训练 PyTorch 闭环
- MSA 到核心特征张量的真实计算
- 真实结构标签生成
- distogram 到坐标优化的基础实现
- 结构评估与报告输出

## 当前 CLI 主链路

当前实际可用的主流程命令如下：

1. `af1 build-features --fasta <target.fasta> --msa <target.msa>`
2. `af1 prepare-dataset --fasta <target.fasta> --msa <target.msa> --native-pdb <native.pdb> --output <sample.npz> --manifest <train.yaml>`
3. `af1 train --config configs/training.yaml --device cpu`
4. `af1 validate --config configs/training.yaml --device cpu`
5. `af1 infer-distogram --sample <sample.npz> --checkpoint <ckpt1.pt> --checkpoint <ckpt2.pt> --output <pred.npz> --rr-output <pred.rr>`
6. `af1 fold --prediction <pred.npz> --output-pdb <pred.pdb> --history-output <pred.history.json> --steps 200 --restarts 3`
7. `af1 evaluate --pred <pred.pdb> --native <native.pdb> --output-prefix <report_prefix>`

说明：

- `infer-distogram` 已支持重复传入 `--checkpoint` 做多 replica 聚合
- `fold` 会同时产出 PDB 和优化历史
- `evaluate` 会输出 `json/csv/md` 三种报告以及 provenance
