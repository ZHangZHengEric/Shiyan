# 中英文 Agent 和无工具问答训练池 v2.3

训练机 `rcrai-4090` 上的主池位于 `/gfs/zhangzheng/shiyan/agent-sft-v2.3/`。训练入口使用该目录下的 `train/` 与 `validation/`，参数为 `--sft_format agent`。同一个模板支持工具调用和普通对话。准备阶段保留完整上下文，未按现有 2K 长度截断。256K 在此处按 262,144 token 计量，模型的上下文扩展属于后续训练工作。

## 实际增量

主池共 **1,292,435 场**，训练 1,279,563 场，验证 12,872 场。消息与工具定义共 **24,337,736,439 字节**。新增 32,871 场中文工具对话，其中 5,739 场有两次以上（含两次）用户发言。原有 499 场加上本批后共有 **33,370 场中文工具会话**。下表按实际验收数量统计。[分片回执](../reference/agent-sft-v23-report.json)

| 分片 | 工具会话 | 无工具问答 | 语言 |
| --- | ---: | ---: | --- |
| MSAgent-Bench | 14,090 | 0 | 中文 |
| CrossWOZ | 4,959 | 0 | 中文 |
| TableQA | 13,822 | 0 | 中文 |
| ToolACE | 726 | 0 | 英文 |
| CMRC2018 | 0 | 10,103 | 中文 |
| OASST1 | 0 | 1,846 | 中文 65，英文 1,781 |

ToolACE 有 127 场使用源对话中已经完成的前缀。新增普通问答合计 **11,949 场**，其中中文 **10,168 场**。本批新增为直接回答或调用，原池的显式推理样本继续保留。Deepexi 单独提供 1,235 条训练和 16 条验证，用于只监督选函数和填参数。[函数选择回执](../reference/agent-sft-zh-selection.json)

全部 14 个新增 JSONL 分片均按 GFS 最终哈希，用拾言 tokenizer 逐行检查过 assistant 目标，包括选函数分片在内共 **46,797 条**。最长 34,975 token，全部低于 262,144 token。这个范围是新数据的实测长度，长窗口训练能力还需训练后验证。[分片长度与目标标签](../reference/agent-sft-v23-labels.json)

全库逐行回读的 34 个主池分片中，**446,336 场完全无工具**（含中文 117,087 场）；800,708 场有实际调用和回包；另有 45,391 场声明了工具但当次没有调用。共核对 2,303,990 个调用及回包，训练与验证的规范化首问交集为 0。公开测试集未加入增量；近似改写和不同任务间的语义重叠仍可能存在。[全量质量回执](../reference/agent-sft-v23-audit.json)

## 新增来源

| 分片 | 训练内容 | 验收依据 |
| --- | --- | --- |
| [MSAgent-Bench](https://modelscope.cn/datasets/iic/MSAgent-Bench) | 中文天气、出行、餐饮、商品查询和文本处理 | 解析原始插件定义和成对的调用、观察块。至少一个参数在历史中出现，回答须引用回包中新出现的值。去除源助手自我介绍、旧调用指令及相同请求与动作的重复变体。结果是发布方提供的模拟观察。 |
| [CrossWOZ](https://github.com/thu-coai/CrossWOZ/tree/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz) | 中文原生多轮酒店、餐馆与景点咨询 | 保留人工对话。根据当轮数据库标注重建调用，以选中实体在官方数据库中的记录作为回包。接入的回合要求初始与最终查询约束一致，相关标注事实可在记录中找到。 |
| [TableQA](https://github.com/ZhuiyiTechnology/TableQA/tree/46aff3e65ff5db1f90a4094a3c4c411f673b3a5c) | 中文表格查询、条件筛选和聚合 | 将金标结构化查询转换成工具参数，在发布方只读 SQLite 数据库执行，以结果生成回答。剔除空结果；同表同查询的多个改写只保留一条。按表留出验证集。 |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 英文通用函数调用、澄清与多轮接续 | 发布方使用规则和模型双层检查。本批解析声明、字面量参数和结果，核对函数名与调用配对。缺失后续观察时，只接收已经调用、收到结果且完成回答的连续前缀，在行元数据记录边界。 |
| [CMRC2018](https://huggingface.co/datasets/hfl/cmrc2018) | 中文无工具阅读问答 | 仅取官方训练集，以原文和问题作输入。逐条验证人工答案在原文的字符偏移和内容。按原文分组切分。 |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | 中英文无工具开放问答与多轮对话 | 仅取官方训练集的人工消息。每条须有至少两次审核且通过，助手回复要求排名第一、质量分至少 0.75。每棵树保留一条完整分支，按树分组切分。 |
| [Deepexi function-calling-small](https://huggingface.co/datasets/Deepexi/function-calling-small) | 中文 API 选择与参数填写 | 多函数候选中选出只读查询函数，参数取值须见于用户请求并通过声明检查。原始数据到调用即结束，单独保存在 `optional-call-selection/`。 |

中文 Agent 分片在各集合的 `zh-agent/`，ToolACE 在 `hf-agent/`，两份新纯问答在 `hf-qa/`，其 `tools` 为空，消息只有用户和助手。选用的上游数据与版本、文件名、哈希及许可分别记录在[中文工具来源](../agent-sft-zh-sources.json)、[Hugging Face 来源](../agent-sft-hf-sources.json)和[函数选择来源](../agent-sft-zh-selection-source.json)。TableQA 的发布仓库采用 GPL-3.0，CMRC2018 为 CC BY-SA 4.0。每条新增样本保留来源行号、许可与可回溯的编号，便于单独取用。

## 复现与读取

```bash
ROOT=/gfs/zhangzheng/shiyan
python scripts/corpus/prepare_zh_agent.py "$ROOT/agent-sft-v2.1" "$ROOT/agent-sft-zh-input-v1" \
  docs/agent-sft-zh-sources.json "$ROOT/agent-sft-v2.2-rebuilt"
python scripts/corpus/prepare_hf_agent_qa.py "$ROOT/agent-sft-v2.2-rebuilt" "$ROOT/agent-sft-hf-input-v1" \
  docs/agent-sft-hf-sources.json "$ROOT/agent-sft-v2.3-rebuilt"
python scripts/corpus/prepare_zh_call_selection.py "$ROOT/agent-sft-hf-input-v1/Deepexi" \
  docs/agent-sft-zh-selection-source.json "$ROOT/agent-sft-v2.3-rebuilt/optional-call-selection"
python scripts/corpus/audit_agent_sft.py "$ROOT/agent-sft-v2.3-rebuilt" "$ROOT/agent-sft-v2.3-rebuilt/audit"
```

输出使用新目录，与基底语料位于同一文件系统，以便硬链接已有分片。可用 `python -m scripts.corpus.check_sft_shard_labels POOL TOKENIZER OUTPUT SHARD...` 对指定分片逐条检查真实 tokenizer 的训练标签。复现 TableQA 聚合的最后几位小数可能受 SQLite 版本影响；正式字节哈希使用 GFS 上实际执行产生的文件。
