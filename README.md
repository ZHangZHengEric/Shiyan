# Shiyan · 拾言

拾言（Shiyan）是一个面向中文结构化抽取的小模型研究项目，采用从零训练的 Decoder-only Transformer。

抽取任务涵盖单轮和多轮输入。给定抽取指令和 JSON Schema，模型每收到一段新原文，就输出截至当前轮的完整结构化结果，并根据新信息更新已有记录。

首个基线约 44.6M 参数，研究跨轮更正、长上下文抽取和推理开销。双卡预训练结果和复现步骤已记录，模型权重待发布。[预训练计划与复现](docs/pretraining-plan.md) · [基线设计](docs/decoder-only-baseline.md) · [训练指南](docs/training.md)

用已有 checkpoint 启动 OpenAI 兼容的本地服务，或在 NVIDIA GPU 和 Apple Silicon 上复测生成速度，见 [vLLM 部署与推理测速](docs/inference.md)。
