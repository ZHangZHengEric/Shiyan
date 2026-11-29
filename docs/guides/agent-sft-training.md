# 拾言 Agent SFT 训练与验收

当前 Shiyan 1 的 2K SFT 使用主语料与身份数据合并后的 token 缓存，训练入口见下文。v2、v2.1 等编号指历史语料快照。本页保留 v2.1 当时的验收统计。[当前缓存记录](../reference/agent-sft-token-cache-20261129.json)

成对版本保留所有原会话，并为每场带思考的会话增加一份关闭思考的样本。原版和副本在同一训练或验证划分中。使用两种形式时，将下文的 `POOL` 设为 `/gfs/zhangzheng/shiyan/sft-paired-20261129/tokens`。仅使用本次新增的 off 副本时，将其设为同目录的 `derived-tokens`。两种入口均按整场长度选择样本。[成对版本统计](../reference/agent-sft-paired-20261129.json)

训练机 `rcrai-4090` 的 `agent-sft-v2.1/` 目录保留历史报告、配方和隔离记录。该快照验收时，消息和工具定义占 **24,204,363,977 字节（24.20 GB）**，训练 1,234,438 场，验证 12,451 场。每行是一场完整会话。[分片与哈希](../reference/agent-sft-v2-report.json) · [固定来源与许可](agent-sft.md)

| 会话 | 数量 | 含义 |
| --- | ---: | --- |
| 原生显式推理 | 932,797 | 至少一个助手回合含可分离的思考字段 |
| 原生直接回答 | 212,216 | 包含项目新增的 12 场身份 QA |
| 派生直接回答 | 101,876 | 从有思考的工具会话移除独立推理字段，保留可见正文、调用、参数、观察与最终回答 |
| 至少两次用户发言 | 549,022 | 其中 328,330 场实际使用工具 |
| 至少两个助手调用回合 | 547,155 | 其中 255,218 场只有一次用户发言，并行的多个调用按一个回合计 |

从含一至两个调用回合的显式推理样本中，按原始行号取模选约四分之一改为直接回答，每场只进入一个集合。发布方可能用推理生成过直接回答，`native_direct` 仅描述公开样本的形态。删除思考字段保留了老师的动作和答案，学生能否在关闭思考时完成同样的任务，需要单独评测。一般会话按规范化首个用户请求分组留出约 1%，身份种子单独指定 10 场训练、2 场验证。相近改写和跨语言重复仍可能存在。

身份规则命中 6 场。另隔离正文带显式分析标记等问题的 475 场，及预览确认存在错误的 1 场 Aya 回答。`excluded/` 按来源记录原始行号和原因。业务客服角色、验证客户身份以及正常讨论第三方模型属于有效任务上下文。规则可能漏掉间接身份问答。[项目身份种子](../../data/agent/shiyan-identity.jsonl)

**中文覆盖**为 107,418 场，占 8.61%。实际使用工具的 767,111 场中，仅 499 场中文，约 0.065%。中文数学样本主要是中文题面和解答配英文推理。要评测中文 Agent，宜单列澄清、用户改口、参数纠错和读取工具返回，按中文助手目标 token 与任务成功率衡量。

## 原始语料选择与 2K 核查

训练机的 `official-sft-20261128/build-20gb.py` 与仓库的 `scripts/corpus/build_raw_sft_pool.py` 使用同一套规则。构建时传入新目录。原始消息先按用户文字标记语言，无法判断时参考其他用户轮和助手正文。跨语言回复、短问候、纯工具调用和只含数字的回答均可进入后续校验。未判定为中英文的记录进入 `und/`，占用非中文预算。中文占比按字节和条数分别核对。来源回执分别记录配额和重复导致的跳过，格式与身份隔离原因由转换回执记录。

字节预算只描述原始池。新 token 缓存的训练、验证回执各有 `context_2048`，按语言列出 2K 内的会话和 assistant token 数，并统计实际调用工具、仅声明工具、普通聊天、短首问和多轮用户消息。短首问按去掉首尾空白后不超过八个字符统计，作为覆盖度指标。

## 控制协议与 loss

调用方传 `reasoning_effort`，模板在新 assistant 回合的 `<|think_start|>` 之后预填强度。已完成回合使用各自记录的强度和推理正文。四档沿用同一套工具和角色协议。

| 档位 | assistant 前缀（聊天模板提供） | SFT 中计入 loss 的内容 |
| --- | --- | --- |
| `off` | 思考起始标记、强度行与思考结束标记 | 可见正文、工具调用及该回合的结束标记 |
| `low / medium / high` | 思考起始标记与强度行 | 思考正文及其结束标记，然后是可见正文、工具调用及回合结束标记 |

系统指令、工具定义、用户发言、工具回包和预填前缀都进入上下文，标签设为 `-100`。批内 padding 同样忽略。模型学习每一轮 assistant 的目标。工具调用产生的 JSON 包含稳定调用 ID、函数名和参数，回包含对应 ID。模板保留原任务的业务约束，并替换已知搜索来源要求模型手写 Thought/Search/Observation 的旧传输说明。

```text
off    <|assistant|>\n<|think_start|>reasoning_effort=off\n<|think_end|>   ← 下一 token 开始作答或调用工具
medium <|assistant|>\n<|think_start|>reasoning_effort=medium\n             ← 下一 token 开始思考，可提前结束
```

优先读取每条助手消息的 `reasoning_effort`。旧训练记录可以用行级标签作为可训练轮的默认值。缺少标签时，用拾言 tokenizer 分别计算各轮思考的 token 数。1–128 为 low，129–512 为 medium，513 及以上为 high。这是长度弱标签。任务难度、决策正确性和模型是否值得花更多计算，需要用同题跨档评测。SFT 教模型响应档位，推理程序可选地限制显式思考长度；后续 RL 可同时考虑工具执行、最终任务成功率和 token 成本。[Qwen3 模式融合训练](https://qwenlm.github.io/blog/qwen3/)

```python
from shiyan.agent import agent_generation_inputs

# tokenizer 与 model 来自保存后的 Agent SFT checkpoint
options = agent_generation_inputs(
    tokenizer, messages, tools,
    reasoning_effort="medium", thinking_budget=128, max_new_tokens=384,
    device=model.device,
)
result = model.generate(**options)
completion = result[0, options["input_ids"].shape[1]:]
```

示例的 128 是本次调用指定的硬上限。助手可以提前结束。把助手当轮实际选择的强度与 `reasoning_content` 存入历史。每收到一次工具回包，带回配对的调用与结果，再为下一助手回合生成前缀与预算。关闭时传 `reasoning_effort="off"`，解码器禁止生成思考边界。普通的解释性文字仍可出现在可见回答里。

## 训练入口

从仓库根目录执行。环境需安装项目的训练依赖，将 `BASE_CHECKPOINT` 指向实际预训练检查点，`OUT` 指向新的训练输出目录。

```bash
POOL=/gfs/zhangzheng/shiyan/sft-tokens-20gb-20261129
scripts/sft.sh --sft_format agent \
  --train_file "$POOL/train" --validation_file "$POOL/validation" \
  --tokenizer_dir /gfs/zhangzheng/shiyan/prepared/tokenizer-v1 \
  --init_from "$BASE_CHECKPOINT" --output_dir "$OUT" --max_seq_length 2048 \
  --do_eval true --eval_strategy steps --per_device_train_batch_size 1
```

按完整会话计算长度，超过窗口时整场跳过，并报告实际保留行数。训练和验证分别传各自的目录。默认 SFT 路线继续使用专门的 `submit_extraction` 模板。Agent checkpoint 随附通用模板，可重新加载。

## 复核

```bash
python scripts/corpus/curate_agent_sft.py "$V1_POOL" data/agent/shiyan-identity.jsonl "$NEW_POOL"
python scripts/corpus/audit_agent_sft.py "$NEW_POOL" "$NEW_POOL/audit"
python -m scripts.corpus.check_agent_previews "$NEW_POOL/audit/previews.jsonl.gz" "$TOKENIZER_DIR" preview-report.json
```

第一步复查输入哈希，按源 ID 做身份清洗、思考字段规范化和拆分。第二步逐行复验全部分片的角色、调用与结果配对、声明、参数顶层类型、必填键、回合终止、思考标签、有效字节与文件哈希，并检查两集首个用户请求的规范化哈希是否重叠。第三步对每个分片、每个集合固定抽取最多 32 场，以真实 tokenizer 重建所有 assistant 目标，逐字对照解码后的监督内容。来源已有模型筛查，部分搜索还有参考答案匹配；大多数模拟工具返回没有可重放的真实环境。机械校验覆盖全量，语义正确性仍取决于具体任务。

### 本次复核结果

全量回读覆盖 22 个 JSONL，计 1,246,889 场、2,251,141 个调用与对应结果。训练集和验证集的首个用户请求哈希交集为 0。保存在 `audit/previews.jsonl.gz` 的 601 场预览全部经过真实 tokenizer，按原消息独立拼出应监督的内容，与实际 labels 解码结果逐字相同。[全量回执](../reference/agent-sft-audit.json) · [逐分片预览检查](../reference/agent-sft-preview-checks.json)

| 预览来源（训练、验证合计） | 检查场数 | 完整会话可放入 2,048 token |
| --- | ---: | ---: |
| 交互式客服 Agent | 64 | 0 |
| 多步搜索 Agent | 41 | 0 |
| 通用工具调用 | 64 | 10 |
| 中文数学 | 64 | 0 |
| 多语安全应答 | 64 | 53 |
| UltraChat 三个多轮分片 | 192 | 145 |
| 中文 Glaive 工具调用 | 36 | 36 |
| Aya 中文问答 | 64 | 64 |
| 拾言身份 QA | 12 | 12 |
| **合计** | **601** | **320** |

按分片定额抽样有意覆盖小来源，不能从 320/601 推算全库保留率。当前默认 2K 工作点会跳过大部分长 Agent 轨迹。24.20 GB 衡量完整会话池，2K 条件下全库实际可训规模尚未计量。预览的档位分布为 off 318、low 10、medium 122、high 151，属于初版长度分桶的结果。

中文 Glaive 验证分片原始第 201 条含两次用户发言。用户要求计算 85 美元账单的 15% 小费，助手调用 `calculate_tip`，环境回传 12.75，助手据此作答，在下一轮回应用户致谢。监督目标包含调用、报告金额的回答和下一轮回应，用户请求、工具回包及工具参数定义均被掩掉。

训练代码在 CPU 上从实际 44,578,816 参数的预训练 checkpoint 初始化，执行一次优化器更新与验证。小配置另外实测保存、恢复后再更新、权重变化、重新加载后四档生成，以及手工移位交叉熵和 Trainer 所用模型 loss 的一致性。仓库 10 个测试全部通过。训练机的 SSH 账号没有 Docker daemon 访问权，本次未运行 GPU DeepSpeed 多卡任务。上述短测验证训练行为，模型的任务成功率需要正式训练后测量。
