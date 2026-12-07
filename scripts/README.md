# 代码与命令入口

从仓库根目录执行以下入口。训练环境和数据格式见[训练指南](../docs/guides/training.md)。Shell 脚本负责选择运行配置，模型和训练逻辑位于 Python 包 [shiyan/](../model/shiyan/)。

| 工作阶段 | 入口 | 对应实现或产物 |
| --- | --- | --- |
| 分词器 | [train_tokenizer.sh](train_tokenizer.sh)、[audit_tokenizer.py](audit_tokenizer.py) | [tokenizer.py](../model/shiyan/tokenizer.py) 训练并导出词表；审计脚本按语言和样本统计分词效果 |
| 预训练 | [pretrain.sh](pretrain.sh)、[双卡配置](pretrain_20ep.sh)、[四卡续训配置](pretrain_full_4gpu.sh) | 共用 [train.py](../model/shiyan/train.py)、[模型配置](../configs/model-44m.json)；[data.py](../model/shiyan/data.py) 处理 token 打包和标签掩码 |
| Shiyan-2 首轮预训练 | [2K 启动脚本](../model/shiyan-2/pretrain.sh) | [训练与断点恢复](../model/shiyan-2/README.md#首轮-2k-预训练)，复用现有 packed 数据与 tokenizer |
| 抽取 SFT | [sft.sh](sft.sh) | [chat.py](../model/shiyan/chat.py) 构造消息与工具定义，[chat_template.jinja](../model/shiyan/chat_template.jinja) 确定序列格式 |
| 推理 | [serve_vllm.sh](serve_vllm.sh)、[bench_inference.py](bench_inference.py) | [部署与复测步骤](../docs/guides/inference.md) |

## 语料制备顺序

1. **获取并校验原始分片。** [download_pretrain_sources.py](corpus/download_pretrain_sources.py) 读取主语料或补充清单，并将已校验分片写入回执。
2. **制作小规模复现数据。** [prepare_pretrain.py](corpus/prepare_pretrain.py) 从原始分片抽样，为分词器和 30M token 试跑生成 JSONL。[完整复现命令](../docs/experiments/pretraining-30m.md)
3. **扩量时建立逐文档缓存。** [cache_pretrain_shards.py](corpus/cache_pretrain_shards.py) 处理主语料，[cache_pretrain_supplements.py](corpus/cache_pretrain_supplements.py) 处理补充来源。另有 [MDN 下载](corpus/download_mdn.sh)、[MDN 代码制备](corpus/prepare_mdn_code.py) 和 [Stack-Edu 抽样](corpus/prepare_stack_edu.py)。
4. **去重并导出训练流。** [index_pretrain_shards.py](corpus/index_pretrain_shards.py) 构建跨分片索引，[prepare_indexed_pretrain.py](corpus/prepare_indexed_pretrain.py) 生成训练目录与验证目录；[pretrain_overlap.cpp](corpus/pretrain_overlap.cpp) 提供重叠检测。

语料工具的源文件集中在 [corpus/](corpus/)。原 `scripts/<文件名>` 路径保留为相对符号链接，已有运行命令仍可使用。

## 本地检查

在仓库根目录安装基本依赖后，运行数据打包测试。测试使用临时的小样本，覆盖文档边界、跨长度复用缓存和二进制训练流读取，在 CPU 上即可执行。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```
