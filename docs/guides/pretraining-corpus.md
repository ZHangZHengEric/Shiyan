# 扩量语料与正式预训练

双卡试跑使用的环境、注意力后端与测量条件见 [30M token 复现实验](../experiments/pretraining-30m.md)。

正式预训练读取 `/gfs/zhangzheng/shiyan/prepared/pretrain` 下的 `train` 和 `validation`。历史分片统计为 **102.29 GB**（中文 45.40、英文 47.05、日/韩/西/法/德/俄/阿语 9.84 GB）。[分片缓存脚本](../../scripts/corpus/cache_pretrain_shards.py)保留文档 ID、正文指纹和逐篇 token。[主语料索引脚本](../../scripts/corpus/index_pretrain_shards.py)跨分片精确去重，并保护固定验证样本。[语料制备脚本](../../scripts/corpus/prepare_indexed_pretrain.py)从索引选取语料，排查训练正文与抽样验证集的近重复，再写入连续 token 流。

| 阶段 | 每卡 microbatch | 累积步数 | 每次完整更新 |
| --- | ---: | ---: | ---: |
| 小 batch 起步 | 8 | 4 | 131,072 token |
| 持续预训练 | 16 | 16 | 1,048,576 token |

首次正式训练使用随机初始化、2K 和 20 epoch，运行 [双卡训练脚本](../../scripts/pretrain_20ep.sh)。启动时评估一次，此后每 500 个优化器 step 同时评估和保存，保留最近 4 个 checkpoint。小 batch 检查可另外用 `--max_steps` 限定预算。按 2K 双卡短测的稳态吞吐，每十亿训练 token 约需 39 分钟，评估和保存另计。

同配置续跑用 `--resume_from_checkpoint`。`--init_from` 仅迁移权重。跨 batch 保留 AdamW 状态、数据游标和学习率进度仍需验证。[SwanLab 接入](training.md#多卡训练)

文档级 token 缓存位于 `cache/pretrain/token-shards-v1/<来源>/`，用于建索引、去重和打包。[补充分片清单](../pretraining-supplements.tsv)记录代码、数学、中文维基新闻及 BAAI 的公开中文金融和法律分片。MDN 补技术说明和教学代码，Stack-Edu 补 SQL 和 TypeScript。代码按原仓库许可筛选，训练时按去重后的 token 数设置各来源权重。

[下载脚本](../../scripts/corpus/download_pretrain_sources.py)接受主语料和补充清单。[补充缓存脚本](../../scripts/corpus/cache_pretrain_supplements.py)处理 Parquet 和中文行业 JSONL。MDN 与 Stack-Edu 分别使用 [MDN 下载](../../scripts/corpus/download_mdn.sh)、[MDN 教学代码](../../scripts/corpus/prepare_mdn_code.py)和 [Stack-Edu 抽样](../../scripts/corpus/prepare_stack_edu.py)。

[MiniMind-3](https://huggingface.co/datasets/jingyaogong/minimind_dataset)公开了轻量及完整版预训练混合集，可参考其短文本抽样和复现流程。拾言继续用可追溯的中英文正文和独立留出集。

## 长上下文

**2K、4K、8K 共用同一份 token 缓存。** 旧 2K 缓存一次性从原始 JSONL 迁移。实测训练缓存 271 → 120 MB，换长度约 0.06 秒，新旧 2K 样本逐项一致。

2K 已验证首尾间的信息路径和 KV 缓存边界。检索准确率仍待验证。混合布局与 `--attention_layout global` 应共用初始化、数据顺序和 token 预算，按证据距离比较检索及跨轮更正。4K、8K 需更新模型位置上限和序列长度，复测质量、吞吐与显存。超过 8,192 token 需 `flash_attention_2`。[布局设计](../reference/decoder-only-baseline.md) · [评测方法](https://arxiv.org/abs/2404.06654)
