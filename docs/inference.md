# vLLM 部署与推理测速

## 在 NVIDIA GPU 上部署

训练产物中的 `model.safetensors`、模型配置、生成配置和 tokenizer 可以直接用于推理。选择保存完毕的 checkpoint。长期部署时，先将这些文件复制到独立模型目录，训练器会轮换清理旧 checkpoint。

在装有 Docker 和 NVIDIA Container Toolkit 的 Linux 主机上，从仓库根目录执行以下命令。将 `MODEL` 和 `GPU` 换成实际目录和预留的推理卡。

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
MODEL=/path/to/checkpoint
GPU=7
PORT=8000 GPU_MEMORY_UTILIZATION=0.15 bash scripts/serve_vllm.sh "$MODEL" "$GPU"
```

脚本固定 vLLM 0.32.0，以 BF16 加载模型。Transformers 后端按配置中的 `layer_types` 为 9 层启用 512-token 滑窗，另 3 层保留全局注意力。示例给当前实例预留所选显卡总显存的 15%，最多同时处理 4 条序列。服务监听宿主机回环地址，按 Ctrl-C 停止前台服务。首次加载时需等待内核编译和预热。[vLLM 服务参数](https://docs.vllm.ai/en/stable/cli/serve/)

在同一主机的另一个终端检查服务并发送文本续写请求。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"shiyan","prompt":"客户将订购数量从两台改为","max_tokens":16,"temperature":0}'
```

预训练 checkpoint 适合测试文本续写和延迟。用 SFT 权重做结构化抽取时，按[训练指南](training.md#调用模型)构造消息和 `submit_extraction` 定义，用同一 tokenizer 的 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 得到 ID 列表，传入上面接口的 `prompt` 字段。客户端可设置 `stop: ["<|im_end|>"]`，解析返回文本中的函数名和参数，并按原 schema 校验。

## 复测单请求延迟

服务器上启动服务时在命令末尾追加 `--no-enable-prefix-caching`，然后在服务器本机执行测速。Mac 使用同一份 checkpoint，在启用 MPS 的 Apple Silicon Python 环境运行。

```bash
# Linux，只需要 Python 标准库
python3 scripts/bench_inference.py --url http://127.0.0.1:8000

# Mac mini，独立环境
python3 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install torch==2.10.0 transformers==4.57.6
python scripts/bench_inference.py --mps /path/to/checkpoint
```

脚本为两端生成相同的合成 token ID，跳过分词耗时。默认输入分别为 128 和 1024 token，单并发、贪心、固定生成 64 token。每种长度先预热 1 次，再测 5 次，分别取各指标中位数。首 token 延迟从发起请求或调用模型算起，解码速度为后 63 个 token 数除以从第一个到最后一个 token 的时间。服务器计入本机 HTTP 流式传输，Mac 计到 Transformers 将 token 交给进程内回调。可用 `--inputs`、`--output` 和 `--runs` 改变测试负载。

### checkpoint-2500 实测

2026-11-27 在同一份 BF16 权重上测得以下中位数。模型来自四卡全量预训练运行 `pretrain-full-4x5090-JV4vKPUq`，权重文件 SHA-256 为 `c13b987c110fa096e80d458e02cbc770e7a6ce5dd492460dbb7dbde2758b6976`。

| 设备与后端 | 输入 token | 首 token | 解码 token/s | 收到第 64 个 token |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 · vLLM 0.32.0 | 128 | 14.4 ms | 692.9 | 105.6 ms |
| RTX 5090 · vLLM 0.32.0 | 1024 | 16.4 ms | 696.6 | 106.8 ms |
| Mac mini M4 16 GB · PyTorch 2.10.0 MPS | 128 | 19.6 ms | 87.7 | 739.9 ms |
| Mac mini M4 16 GB · PyTorch 2.10.0 MPS | 1024 | 97.3 ms | 70.5 | 990.6 ms |

服务器使用单张与其他进程共享的 GPU 7，GPU 3–6 同时用于训练。Mac 使用 Transformers 4.57.6、SDPA 和 KV cache。表中数据适用于热模型、单请求的续写负载。
