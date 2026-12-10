# 拾言 Shiyan

拾言从一个可复现的中文结构化抽取任务出发，公开模型配置、数据制备方法、训练代码和推理测量条件。仓库同时维护语言模型、3D 重建和音视频生成实验。

| 模型 | 研究方向 |
| --- | --- |
| [Shiyan](model/shiyan/) | 44.58M 参数的中文结构化抽取基线 |
| [Shiyan-2](model/shiyan-2/) | 面向对话、工具调用与结构化抽取的共享底座 |
| [Shiyan 3D](model/shiyan-3d/) | 从图片重建带颜色和材质的 3D 网格 |
| [Shiyan Video](model/shiyan-video/) | 块级流式音视频生成；[当前模型设计](docs/shiyan-video.md) · [视觉重建实验](docs/experiments/shiyan-video/README.md) |

[模型原理](docs/tutorials/parameter-budget.md) · [预训练复现](docs/experiments/pretraining-30m.md) · [部署与测速](docs/guides/inference.md) · [MIT 许可](LICENSE)

![Shiyan 基线的 12 层注意力布局。每组三层局部滑窗接一层全局注意力，共重复三组。](docs/assets/shiyan-baseline.svg)

## 一个问题，贯穿整个项目

老周说“我要两台显示器”，小林随后说“我也要三台”，最后老周补充“我的改成一台”。给定订购明细的 JSON Schema，模型需要在每轮输出完整结果。第三轮的目标是：

```json
{"orders":[{"buyer":"老周","quantity":1},{"buyer":"小林","quantity":3}]}
```

生成合法 JSON 只是其中一步。模型还要认出“我的”指向谁、采用最新数量、保留另一位买家的记录。把更正和原订单隔开 512 个 token，就可以研究局部滑窗和全局注意力能否把远处证据带到输出位置。[任务协议与评测设计](docs/reference/decoder-only-baseline.md)

[文档目录](docs/README.md) · [代码与脚本入口](scripts/README.md)

## 从哪里开始

| 你想弄懂什么 | 动手做什么 | 阅读入口 |
| --- | --- | --- |
| 44.58M 个参数是怎么算出来的？ | 用 Python 标准库读取模型配置，拆算词表、注意力和前馈层 | [第一课：算清参数账](docs/tutorials/parameter-budget.md) |
| 一份原始语料如何变成训练样本？ | 按分片清单校验文件，训练 BPE 分词器，检查打包边界 | [语料与复现步骤](docs/experiments/pretraining-30m.md) |
| 预训练如何衔接到抽取任务？ | 对照同一段会话，查看预训练和监督微调分别在哪些位置计算损失 | [训练指南](docs/guides/training.md) |
| 小模型在手边的机器上有多快？ | 用同一 checkpoint 测首 token 延迟、解码速度和完整响应时间 | [vLLM 与 Mac 测速](docs/guides/inference.md) |

## 已有实验记录

| 实验 | 条件 | 观测结果 |
| --- | --- | --- |
| [预训练注意力对照](docs/experiments/pretraining-30m.md) | 2 × RTX 5090，30M token 语料，2,048 序列长度；同一数据、种子与批量 | 优化滑窗将双卡稳态吞吐从 304,168 提至 **362,047 token/s**（+19.0%）；两组最终验证 loss 均约 8.042 |
| [服务器推理](docs/experiments/inference-2500.md) | 单张 RTX 5090，vLLM 0.32.0，BF16；128 输入 / 64 输出 | 首 token **14.4 ms**，解码 **692.9 token/s** |
| [桌面推理](docs/experiments/inference-2500.md) | Mac mini M4 16 GB，PyTorch MPS，BF16；同一权重与输入 | 首 token **19.6 ms**，解码 **87.7 token/s** |

两项推理记录均使用预训练 `checkpoint-2500`，单并发，每种长度预热后测 5 次取中位数。服务器计入本机 HTTP 流式传输，Mac 计至进程内回调。抽取质量需另外用快照完全正确率、字段归属错误率和跨轮误改率评估。基线模型权重待发布。

## Shiyan-2

Shiyan-2 的默认参考实现有 **44,522,764 个参数**。六层结构完全相同，权重独立。每层用当前查询查看 256-token 大块摘要，按需展开 16-token 小块，再读选中的原文和最近 64 个 token。门控在预训练中学习，推理时可以展开任意数量的可见旧块。目标上下文为 **256K（262,144 个 token）**。[架构、门控训练与验证](model/shiyan-2/README.md)

## Shiyan 3D

冻结基线接收同一物体的 1–8 张照片，输出带 PBR 贴图的 GLB 或带顶点基础色的 OBJ。[模型入口、数据准备与实验归档](model/shiyan-3d/)

## 许可

本仓库的原创代码与教学文档采用 [MIT 许可证](LICENSE)。第三方语料按各数据源的许可和使用条款获取与使用。模型权重的许可将在权重发布时列明。[主语料清单](docs/pretraining-sources.tsv) · [补充语料清单](docs/pretraining-supplements.tsv)
