# 拾言文档

第一次接触小语言模型，可以从[参数预算教程](tutorials/parameter-budget.md)开始。复现实验时，从下表的实验记录进入可以直接找到数据版本、硬件、参数和测量口径。

| 目录 | 内容 |
| --- | --- |
| [tutorials/](tutorials/) | [用 Python 算出基线的 44,578,816 个参数](tutorials/parameter-budget.md)，并解释滑窗对参数量和缓存的不同影响 |
| [guides/](guides/) | [安装、分词器与训练](guides/training.md) · [Agent 与纯问答语料](guides/agent-sft-v23.md) · [扩量语料与正式预训练](guides/pretraining-corpus.md) · [部署服务与推理测速](guides/inference.md) |
| [reference/](reference/) | [基线设计](reference/decoder-only-baseline.md)，包括会话协议、输入输出示例、注意力布局和质量评测定义 |
| [experiments/](experiments/) | [30M token 双卡预训练对照](experiments/pretraining-30m.md) · [同一 checkpoint 的服务器与桌面推理对照](experiments/inference-2500.md) · [RTX 5090 上的 BF16 与 FP8 延迟和生成速度](experiments/inference-bf16-fp8-26500.md) |
| [Shiyan 3D](../model/shiyan-3d/) | [数据制备、训练与推理](shiyan-3d.md) · [冻结基线与实验归档](../experiments/shiyan-3d-scale/BASELINE.md) |
| [Shiyan Video](shiyan-video.md) | [重建、视觉头与多步采样实验](experiments/shiyan-video/README.md) |

## 从清单追到代码

[主语料清单](pretraining-sources.tsv)和[补充语料清单](pretraining-supplements.tsv)锁定下载来源与校验值。下载、逐文档缓存、去重索引和训练流导出由[语料工具](../scripts/corpus/)完成。运行入口和适用的数据阶段见[脚本索引](../scripts/README.md)。

下一代底座的[架构与可运行示例](../model/shiyan-2/README.md)说明 64-token 滑窗、块级全局注意力与稀疏回读的实现。[共享底座参数分配对照](../experiments/shared_backbone/README.md)列出其他研究方案。后续产生实测结果时，可在 `docs/experiments/` 记录对应 checkpoint、复现命令、环境和观测值，并从设计文档链接到记录。
