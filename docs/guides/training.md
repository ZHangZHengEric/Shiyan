# 训练拾言

使用 Hugging Face Transformers 的原生 Qwen3 Decoder-only 实现，从随机权重训练拾言。基线配置包含 GQA、RoPE、SwiGLU、共享嵌入、9 层滑窗注意力和 3 层全局注意力。原生实现额外带有 Q/K RMSNorm，16,384 词配置共 44,578,816 个参数。

双卡预训练的固定数据、完整命令和实测结果见[预训练计划与复现指南](../experiments/pretraining-30m.md)。

## 安装

训练服务器使用配有 CUDA 版 PyTorch 的 Python 环境。在仓库根目录执行：

```bash
python -m pip install -e '.[train]'
```

## 数据

预训练和分词器接受 UTF-8 JSONL，每行一篇文档：

```json
{"text":"老周订了两台显示器。后来改成一台。"}
```

首次预训练试处理用 `scripts/corpus/prepare_pretrain.py`。原始数据按数据集和语言分目录。将固定版本的分片放在 `fineweb2-hq/zh/` 和 `fineweb-edu/en/`，使用 `fineweb2-hq-cmn-00000.parquet` 和 `fineweb-edu-en-00000.parquet` 这样的文件名。训练机的原始数据目录是 `/gfs/zhangzheng/shiyan/raw/`，其中 `wikipedia/zh/` 和 `wikipedia/en/` 保存文体扩展语料。以下以 `data/raw` 为例。

```bash
python scripts/corpus/prepare_pretrain.py --raw-dir data/raw --output-dir runs/tokenizer-sample
scripts/train_tokenizer.sh --input runs/tokenizer-sample/train.jsonl \
  --eval-input runs/tokenizer-sample/validation.jsonl --output-dir runs/tokenizer
python scripts/corpus/prepare_pretrain.py --raw-dir data/raw --output-dir runs/pretrain-data \
  --tokenizer runs/tokenizer --train-tokens 30000000
```

第一步按 UTF-8 正文字节抽样，第三步按拾言分词器的正文 token 数抽样。每次生成 `train.jsonl`、`validation.jsonl` 和 `manifest.json`。试跑时将预训练脚本的 `--train_file` 指向 `runs/pretrain-data/train.jsonl`，启用评估时将 `--validation_file` 指向同目录的 `validation.jsonl`。脚本执行基础正文过滤、正文邮箱替换、按主机名限制占比及规范化精确去重。正式扩量还需验证近重复去重和独立抽取盲测隔离。

用 `--sample-mib 1024` 制备 1 GiB 的分词器训练正文。脚本轮流从多个分片读取文档，并按规范化全文哈希留出验证样本。用 `python -m scripts.audit_tokenizer --tokenizer <新分词器目录> --reference-tokenizer <试跑分词器目录> --eval-input <验证JSONL>` 检查字符往返、数字、控制标记、抽取模板和分语言 token 数，记录词表文件的 SHA-256。

预训练对文档批量分词，用 BOS、EOS 标记边界，将相邻文档连续拼成 `--max_seq_length` 的固定长度块。每块的首 token 和文档 BOS 不计入 loss，文档之间使用普通因果注意力。每个分区只舍弃最后一个未满长的余块。整个分区不足一块时保留一条短样本。连续 token ID 和文档起点存入 Hugging Face Datasets 的 Arrow 缓存。分词器和输入文件固定时，2K、4K、8K 共享同一缓存，训练时按所需长度读取。旧的固定块缓存迁移时需要从 JSONL 分词一次。断点续跑时保持原序列长度和打包方式。

SFT 每行是一场会话，字段值按 JSON 原类型保存：

```json
{"prompt":"提取最终确认的订购数量。遇到更正时，以最新的明确数量为准。","schema":{"type":"object","properties":{"quantity":{"type":"integer"}},"required":["quantity"]},"turns":[{"message_id":"m1","speaker":"老周","source":"我要两台。","target_snapshot":{"quantity":2}},{"message_id":"m2","speaker":"老周","source":"改成一台。","target_snapshot":{"quantity":1}}]}
```

SFT 通过分词器保存的 `chat_template.jinja` 渲染 `system`、`user` 和 `assistant.tool_calls`。指令和 `submit_extraction` 工具定义在会话开头写入一次，原始 schema 用作函数的 `parameters`。

```text
<|bos|><|system|>
提取最终确认的订购数量。遇到更正时，以最新的明确数量为准。
<|tools|>
[{"type":"function","function":{"name":"submit_extraction","description":"提交截至当前轮的完整抽取结果。","parameters":{"type":"object","properties":{"quantity":{"type":"integer"}},"required":["quantity"]}}}]<|im_end|>
<|user|>
{"message_id":"m1","speaker":"老周","text":"我要两台。"}<|im_end|>
<|assistant|>
<|tool_call|>
{"name":"submit_extraction","arguments":{"quantity":2}}<|im_end|>
<|user|>
{"message_id":"m2","speaker":"老周","text":"改成一台。"}<|im_end|>
<|assistant|>
<|tool_call|>
{"name":"submit_extraction","arguments":{"quantity":1}}<|im_end|>
```

分词器从训练语料构建，预训练和 SFT 共用同一份分词器。SFT 只监督每轮工具调用的 JSON 和结束符，超长会话会报告文件和行号。

## 分词器

- 数字符号在 BPE 前逐字符切分。ASCII 数字只使用 `0` 到 `9` 十个 token，例如 `20261127` 编为 `2 / 0 / 2 / 6 / 1 / 1 / 2 / 7`。保留前导零、全角数字、负号、小数点和科学计数法的原始写法。
- Unicode 标点和 ASCII 符号在 BPE 前单独切成连续片段，字母、文字、空白和数字不会与这些标点合并。纯标点组合仍可合并，例如 JSON 中的 `":`。中日韩文字与相邻英文分开预切。256 个字节兜底，保留大小写和空白。
- `--vocab-size` 是最终上限。语料先按完整文档或会话精确去重，再按可学习的词表容量多训练约 25% 的候选。回放时，默认要求词片至少在 2 篇去重后的文档或会话中累计出现 8 次。候选按实际出现次数和字节跨度排序，合并组件也计入最终预算。候选足够时，后排的合格词片可以补上排在前面但未达标的词片。合并目标默认最多 24 个字节。
- `--sft-input` 读取训练会话，并使用同一套对话模板提取待分词文本，覆盖实际出现的 schema、字段名、原文和工具调用 JSON。一个会话算一份文档，模板插入的控制标记自带 ID。
- 当前启用 9 个特殊 token。另预留 16 个有明确用途的 token 和 48 个通用 ID，有名的包括扩展角色、工具返回、思考、视觉、音视频和中间补全。预留 ID 计入词表，导出模型默认屏蔽这些 ID 的生成。扩展已有模型时可以用模板引用原 ID，再提供对应的训练数据并解除该 ID 的生成抑制。

生成目录中的 `tokenizer_audit.json` 记录去重数量、候选与最终词表大小、每个词片的用量、纯 ASCII 数字词片数、必要的合并组件和预留 ID。用 `--eval-input` 和 `--sft-eval-input` 分别统计纯文本和 SFT 留出集的每千字符 token 数、单文档 P95、最大 token 数及与训练集完全相同的文档数。SFT 审计只计普通文本，数据划分仍需避免近重复样本。新模型按实际词表大小初始化。续跑使用原分词器和原模板，开启新训练阶段可以在保持分词器和词表 ID 一致的前提下更新模板。

## 多卡训练

```bash
scripts/train_tokenizer.sh --input data/pretrain.jsonl --sft-input data/sft.jsonl \
  --output-dir runs/tokenizer

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 scripts/pretrain.sh \
  --tokenizer_dir runs/tokenizer --train_file data/pretrain.jsonl \
  --output_dir runs/pretrain --max_seq_length 2048 --max_steps 1000 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
  --learning_rate 3e-4 --save_steps 100 --save_total_limit 3 --logging_steps 10

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 scripts/sft.sh \
  --tokenizer_dir runs/tokenizer --train_file data/sft.jsonl \
  --init_from runs/pretrain --output_dir runs/sft --max_seq_length 2048 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
  --max_steps 500 --learning_rate 1e-4 --save_steps 100 --logging_steps 10
```

两个训练脚本默认使用 BF16、梯度检查点和 DeepSpeed ZeRO-2。`NPROC_PER_NODE` 对应本次可见 GPU 数，默认 1。SFT 的 `--init_from` 加载预训练权重，并开始新的训练阶段。

接入 SwanLab 时，将账号凭据通过 `SWANLAB_API_KEY` 注入进程，并设置 `SHIYAN_REPORT_TO=swanlab`。默认项目为 `shiyan`，可用 `SHIYAN_SWANLAB_PROJECT`、`SHIYAN_SWANLAB_WORKSPACE` 和 `SHIYAN_SWANLAB_LOG_DIR` 配置项目、工作空间和本地日志目录。训练机凭据从账号私有文件读取，训练入口使用 SwanLab SDK 提供的 Transformers 回调。每次训练加上 `--run_name` 区分实验，`--logging_steps` 和 `--eval_steps` 控制指标上报频率。[SwanLab 集成](https://docs.swanlab.cn/guide_cloud/integration/integration-huggingface-transformers.html)

- 复制并修改 `configs/model-44m.json` 可配置层数、宽度、头数、词表和上下文长度。新实验加 `--attention_layout global` 可运行全局注意力对照。初版命令针对 2K。更长上下文需单独验证内核、显存和抽取质量。
- 用原运行参数追加 `--resume_from_checkpoint runs/pretrain/checkpoint-100` 可恢复模型、优化器和训练进度。续跑使用相同的 GPU 数、数据、批大小和梯度累积。也可用 `--resume_from_checkpoint latest` 选择输出目录中步数最大的 checkpoint。
- 可加 `--validation_file data/validation.jsonl --eval_strategy steps --eval_steps 100` 记录验证集 loss。
- 训练产物可用 `AutoModelForCausalLM.from_pretrained("runs/pretrain")` 和 `AutoTokenizer.from_pretrained("runs/pretrain")` 加载。

## 调用模型

用 `AutoTokenizer.from_pretrained("runs/sft")` 加载模板。传入 `system` 指令、`user` 消息和工具定义，使用 `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True)` 生成助手前缀。每条 `user.content` 是包含 `text` 和可选 `speaker`、`message_id` 的 JSON 字符串。若继续一场会话，把先前的返回值写入 `assistant.tool_calls[0].function.arguments`，再追加新 `user` 消息。SFT 产物以 `<|im_end|>` 停止生成，应用解析调用并按原 schema 校验 `arguments`。
