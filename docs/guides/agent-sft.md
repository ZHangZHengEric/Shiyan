# Agent SFT 语料

训练机 `rcrai-4090` 上，本次语料位于 `/gfs/zhangzheng/shiyan/agent-sft-v1/`。原始分片在 `raw/`，清洗后的逐会话 JSONL 在 `pool/`。每个输出分片沿用发布仓库和源文件目录，`pool/report.json` 记录逐文件的条数、字节、哈希、语言、推理模式、工具调用和过滤原因。

当前语料为 [v2.3 中英文 Agent 与无工具问答](agent-sft-v23.md)，训练使用[推理控制和助手目标掩码](agent-sft-training.md)。以下记录 v1 来源池。

## 本批验收结果

6 个公开来源、10 个原始文件共 28.41 GB。清洗后保留 **1,247,359 场会话**，消息与工具定义合计 **24,517,825,498 字节（24.52 GB，22.83 GiB）**。含逐行溯源字段的 JSONL 实际占 24.60 GB。上游数据卡保存在 GFS 的 `cards/`，每个成品分片的哈希、拒收原因与字节数在[逐片验收报告](../reference/agent-sft-report.json)中。

| 会话类型 | 带显式 thinking | 无显式 thinking | 合计 |
| --- | ---: | ---: | ---: |
| 有实际工具调用与回包 | 767,084 | 499 | 767,583 |
| 纯对话或该次未调用工具 | 268,069 | 211,707 | 479,776 |
| 合计 | 1,035,153 | 212,206 | 1,247,359 |

共有 2,255,728 次调用与对应回包。按来源的主语言标记，英文 1,067,571 场、中文 107,413 场，德、西、法、意、日文合计 72,375 场。中文含数学推理 88,594 场、安全应答 14,454 场、人工原创问答 3,866 场、工具调用 499 场。英文工具轨迹及中文数学推理均以显式 thinking 为主，中文数学的推理字段为英文。全部无 thinking 工具轨迹来自中文 Glaive 子集。

通用工具分片中，96,671 条因缺完整最终答复被排除，56,627 条因调用参数不合格被排除。搜索分片从 5,968 条中保留 1,642 条，4,310 条因最终答案无法与参考实体严格匹配被排除，其余 16 条未通过结构检查。

## 数据来源

| 发布方与选用分片 | 用途与质量依据 | 发布许可 |
| --- | --- | --- |
| [NVIDIA Nemotron-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/tree/7c804833427f633ccd53b582dbf02525fd680f78)，interactive_agent、tool_calling、search | 英文客服、通用工具和多步搜索。通用工具子集经模型评审筛掉不一致和错误调用，客服场景覆盖 838 个领域。工具环境含模拟返回。 | CC BY 4.0，来源另列 Apache 2.0、MIT |
| [NVIDIA Nemotron-SFT-Multilingual-v1](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Multilingual-v1/tree/22c86505762a7c595abee309d720084351c9f4ba)，math_zh | 中文提问和作答，英文显式推理。发布方按启发式规则过滤翻译错误和幻觉。 | CC BY 4.0，部分派生来源为 CC BY-SA 4.0，保留逐条许可 |
| [NVIDIA Nemotron-SFT-Safety-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Safety-v2/tree/8a40a63c9a1a340874b874f980953be53bff0a07)，train | 英、中、德、西、法、意、日七种语言的安全应答。译文经过回译相似度过滤与人工抽检，响应接受模型和规则筛查。 | CC BY 4.0，来源另列 Apache 2.0、MIT |
| [Hugging Face H4 UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a)，train_sft | 英文多轮直接应答。H4 过滤了模板化自我描述，修复了大小写问题，用于 Zephyr 的 SFT。只选训练对话。 | MIT |
| [LlamaFactory Glaive Toolcall ZH](https://huggingface.co/datasets/llamafactory/glaive_toolcall_zh/tree/12cc99d1f129825c475d7df04a169b6d7468a518)，中文调用子集 | 中文选工具、传参、消费返回和作答。仅保留含中文请求和实际调用的结构合格会话。 | Apache 2.0 |
| [Cohere Labs Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2)，default/train | 取简体和繁体中文的人类原创指令与回答。作者通过志愿者标注和质量抽检构建，按语言代码和标注类型选取。 | Apache 2.0 |

## 读取与验收

一行对应一场完整会话。`messages` 保存有序角色、正文、显式 `reasoning_content`、结构化 `tool_calls` 及工具结果。`tools` 保存函数声明，函数调用的 `arguments` 是可解析为对象的 JSON 字符串。`provenance.source_row` 是从 1 开始的原始行号（JSON 数组用元素序号），与输出分片路径、[固定版本清单](../agent-sft-sources.tsv)共同定位原始样本。

清洗要求用户、助手和工具角色衔接正确，最终助手有正文。每个调用须能在声明里找到，参数须是 JSON 对象，检查必填键、顶层类型、枚举及显式禁止的额外属性。返回须能与待完成调用一一对应，原数据缺 ID 时只在仅有一个待完成调用的情况下配对。对于搜索轨迹，脚本提取助手的最终答案段（无标记时取末行），按 Unicode、大小写、空白和标点规范化，仅保留与发布方目标实体完全一致的答案。统一调用 ID 后，对规范化的消息和工具定义做全库 SHA-256 精确去重。部分可用于单步调用训练的原始记录会因缺少最终答复被筛掉，原始文件仍可单独读取。

`thinking` 表示会话至少有一轮助手带非空推理字段或完整显式思考块。`no_thinking` 会话没有这类显式标记。工具数按实际助手调用计数。语言采用来源标签，数学样本的语言表示问题和最终答案的语言。容量验收统计紧凑 UTF-8 JSONL 中 `messages` 和 `tools` 的字节，单独列出溯源元数据和原始文件的大小。可从报告逐片重算。

## 复现

在仓库根目录运行，清洗环境需要 Python 3.10+、PyArrow 和 orjson。本次使用 PyArrow 23.0.1 和 orjson 3.11.7。输出目录须是新目录。

```bash
ROOT=/gfs/zhangzheng/shiyan/agent-sft-v1
python3 scripts/corpus/download_pretrain_sources.py \
  --manifest docs/agent-sft-sources.tsv --raw-dir "$ROOT/raw" \
  --receipt "$ROOT/download-receipt.json" --workers 4
python3 scripts/corpus/prepare_agent_sft.py \
  --manifest docs/agent-sft-sources.tsv --raw-dir "$ROOT/raw" \
  --output-dir "$ROOT/pool-rebuilt"
```

v1 是来源池。带身份清洗、数据划分和拾言模板适配的交付见 [v2.1 训练说明](agent-sft-training.md)。
