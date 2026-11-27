# Shiyan · 拾言

拾言（Shiyan）是一个面向中文结构化抽取的小模型研究项目，采用从零训练的 Decoder-only Transformer。

抽取任务涵盖单轮和多轮输入。给定抽取指令和 JSON Schema，模型每收到一段新原文，就输出截至当前轮的完整结构化结果，并根据新信息更新已有记录。

首个基线约 44.6M 参数，研究跨轮更正、长上下文抽取和推理开销。训练代码已提供，模型权重和实测结果待发布。[基线设计](docs/decoder-only-baseline.md) · [训练指南](docs/training.md)
