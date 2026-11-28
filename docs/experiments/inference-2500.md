# checkpoint-2500 推理实测

单请求、贪心解码，固定生成 64 个 token。每种输入长度先预热一次，再测五次，分别取各项指标的中位数。服务器计时包含本机 HTTP 流式传输，Mac 计至 Transformers 回调。[部署环境、测量口径与复测命令](../guides/inference.md#复测单请求延迟)

2026-11-27 在同一份 BF16 权重上测得以下中位数。模型来自四卡全量预训练运行 `pretrain-full-4x5090-JV4vKPUq`，权重文件 SHA-256 为 `c13b987c110fa096e80d458e02cbc770e7a6ce5dd492460dbb7dbde2758b6976`。

| 设备与后端 | 输入 token | 首 token | 解码 token/s | 收到第 64 个 token |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 · vLLM 0.32.0 | 128 | 14.4 ms | 692.9 | 105.6 ms |
| RTX 5090 · vLLM 0.32.0 | 1024 | 16.4 ms | 696.6 | 106.8 ms |
| Mac mini M4 16 GB · PyTorch 2.10.0 MPS | 128 | 19.6 ms | 87.7 | 739.9 ms |
| Mac mini M4 16 GB · PyTorch 2.10.0 MPS | 1024 | 97.3 ms | 70.5 | 990.6 ms |

服务器使用单张与其他进程共享的 GPU 7，GPU 3–6 同时用于训练。Mac 使用 Transformers 4.57.6、SDPA 和 KV cache。表中数据适用于热模型、单请求的续写负载。
