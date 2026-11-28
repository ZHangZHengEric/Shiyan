# 拾言 Agent SFT 的工具格式

训练入口使用 `--sft_format agent`，分别读取通过校验的 `train/` 和 `validation/`。原始 JSONL 分片用于追溯。每条训练记录有顶层 `messages` 和 `tools`。无工具问答使用空列表。工具定义、调用以及工具回包在同一条记录里。

```json
{
  "tools": [{"type":"function","function":{"name":"lookup_order","description":"查询订单状态","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"],"additionalProperties":false}}}],
  "messages": [
    {"role":"user","content":"查一下订单 A17 的状态。"},
    {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup_order","arguments":"{\"order_id\":\"A17\"}"}}]},
    {"role":"tool","tool_call_id":"call_1","name":"lookup_order","content":"已发货"},
    {"role":"assistant","content":"订单 A17 已发货。"}
  ]
}
```

转换器可读取顶层、系统消息或首次调用前用户消息中发布方提供的工具定义。它将参数解析为 JSON 对象，按对应函数的 JSON Schema 校验，再序列化为模板读取的 JSON 字符串。嵌套对象、数组、枚举、必填字段、额外字段限制和本地引用均按声明的约束处理。声明冲突、引用外部 schema、调用未声明函数、参数不合规或回包无法配对时，整场会话计入拒绝清单。

多条 `system` 消息按原位置进入上下文。工具总表仅在开头的 system 段出现一次。强度标记在各自助手轮的 `<|think_start|>` 后。后续 system 消息与原始系统正文一样屏蔽 loss。

并行调用各有独立 ID，回包按 ID 关联。仅剩一个待回包调用时可补上原数据省略的 ID。上游明确声明用于结束任务的 `finish` 可以作为最后一个动作，原有调用和参数完整保留。

模板通过 `<|tools|>` 提供工具定义，用 `<|tool_call|>` 和 `<|tool_call_end|>` 包住调用。训练仅监督可训练的助手输出。上游明确标记为历史上下文的助手轮保存为 `trainable: false`。这类历史仍参与后续预测。工具定义、用户输入与工具返回值的标签均为 `-100`。

下次推理传入结构化历史消息时，保留助手的 `reasoning_content`。模板在同轮工具续调及下一条用户消息到来时都会渲染已有推理，即使新回复设为 `off`。应用应在助手历史消息中保存当时实际选择的 `reasoning_effort`，与 `reasoning_content` 一起回传。新回复的 `off` 在预填强度后立即关闭 thinking 段。训练可整场编码，仅供上下文的助手轮仍保留其原始推理。

在仓库根目录安装 `.[corpus]` 后可重建和验收分片。

```sh
python -m scripts.corpus.prepare_raw_agent_shards "$RAW_POOL" "$READY_POOL"
python -m scripts.corpus.audit_raw_agent_shards "$READY_POOL"
python -m scripts.corpus.check_agent_previews "$READY_POOL/audit/previews.jsonl.gz" "$TOKENIZER" "$READY_POOL/audit/labels.json" --context-length 262144
```

原始池的 `manifest.json` 记录来源、版本和每片 SHA-256。训练池中的 `report.json` 记录各分片的保留与拒绝原因，`audit/receipt.json` 记录复核后的调用数和分片校验和。训练记录的 `provenance.raw_shard` 和从 1 开始的 `raw_row` 能定位原文。

## 直接使用 token 缓存

主池的训练和验证入口为 `/gfs/zhangzheng/shiyan/sft-tokens-20gb-20261128/train/` 和同级的 `validation/`，使用 `--stage sft --sft_format agent`。拾言身份样本在独立的 `sft-identity-tokens-20261128/`。每行 Arrow 保留整场会话的 `input_ids`、`attention_mask` 和 `labels`。训练入口按设定的上下文长度选择可完整容纳的会话，直接读取缓存。分词器、模板或编码规则与缓存记录不同会触发错误。

重建时，从仓库根目录运行以下命令。`$READY_POOL` 需要包含训练、验证 JSONL 分片和已验收的 `audit/receipt.json`。

```sh
python -m scripts.corpus.cache_agent_sft "$READY_POOL" "$TOKENIZER" "$TOKEN_CACHE" --workers 8
```
