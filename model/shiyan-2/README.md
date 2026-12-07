# Shiyan-2 共享预训练底座

Shiyan-2 面向小参数对话、工具调用和纯抽取。目标上下文为 256K（262,144 个 token）。默认 PyTorch 模型包含 **44,522,764 个唯一参数**，与 Shiyan 基线的 44,578,816 个相差 56,052 个（约 0.13%）。两条下游路线可以从同一份预训练权重出发。

## 首轮 2K 预训练

训练样本长度为 **2,048**，模型配置保留 262,144 的上下文上限。使用项目训练环境，从仓库根目录运行。下例中的 `PACKED_ROOT` 包含已切分的 `train/` 与 `validation/`，`TOKENIZER_DIR` 指向生成该缓存的分词器，`RUN_DIR` 是本次训练的输出目录。启动前用 `CUDA_VISIBLE_DEVICES` 选择分配给本次训练的卡。

```bash
bash model/shiyan-2/pretrain.sh "$PACKED_ROOT" "$TOKENIZER_DIR" "$RUN_DIR"

# 中断后，从最近的 checkpoint 接着训练
bash model/shiyan-2/pretrain.sh "$PACKED_ROOT" "$TOKENIZER_DIR" "$RUN_DIR" --resume_from_checkpoint latest
```

默认单卡 BF16、每卡微批量 1、累积 8 次，即每次优化更新每卡处理 16,384 个 token。首次从随机权重开始。启动脚本默认训练一轮，每 500 步验证和保存，保留最近 3 个 checkpoint；末尾可追加 Trainer 参数覆盖这些设置。多卡启动时将 `NPROC_PER_NODE` 设为已分配的可见卡数。首次检查数据时可在新的输出目录追加 `--max_steps 2 --gradient_accumulation_steps 1 --eval_steps 1 --max_eval_samples 1 --save_steps 1`。

入口复用 Shiyan 的 packed 数据读取、分词器校验及文档开头的标签掩码。训练使用下一词交叉熵与可微读量成本。启动时和每次定期验证都在同一批文本上比较软门、硬门和等块数随机回读。checkpoint 包含 Shiyan-2 架构参数、分词器、模型权重及 Trainer 续训状态。加载导出模型时，在本目录内使用 `Shiyan2PretrainModel.from_pretrained(path).backbone`（从 `shiyan2.training` 导入），即可访问逐层回读和推理缓存接口。[训练入口](pretrain.py) · [模型与 checkpoint 适配](shiyan2/training.py)

软门单卡验收使用 RTX 5090 和真实 packed 数据。完整 44.52M 模型连续训练两个 2K BF16 优化步，再从第一步恢复并重跑第二步。56 个权重张量、AdamW 状态和学习率调度器状态完全一致，温度均恢复到 0.25。第二步在两条验证样本上的下一词交叉熵为软门 9.36104、硬门 9.36067、等块数随机回读 9.36078。硬门平均每层每个有效查询读取 186.0 个旧 token。这次短程测试验证训练链路，选择性和长程收敛仍需在更大的留出集上检验。

## 同一种层重复六次

词嵌入 → 分层稀疏注意力与 SwiGLU × 6 → RMSNorm → 共享词表头。首版六层均采用相同的分块门控注意力和普通加法残差，各层权重独立。残差宽度 512，8 个查询头共享 1 个 KV 头，头宽 64，逐 token 的 FFN 宽度为 3,536。每层都能重新选择全文中的旧块。

| 一个 token 在一层里经历的计算 | 读取范围 |
| --- | --- |
| 查看大块摘要 | 每 16 个 token 的内容 K/V 取均值得到小块摘要，每 16 个小块的均值得到 256-token 大块摘要。对可见的大块做 attention，将摘要 V 的加权和送入残差路径。 |
| 打开大块的门 | 同一份大块相关性分数加本层学到的大块偏置，大于零就展开。 |
| 打开小块的门 | 只给已展开区域里的小块打分，加本层学到的小块偏置，大于零就读取其中的旧 token。 |
| 读原文并更新表示 | 对入选的旧 token 和最近 64 个位置做一次联合 attention；重叠位置只计一次。与摘要输出相加，经输出投影、残差及一层 SwiGLU 传给下一层。 |

摘要有 **16 和 256 token 两级**。在 256K 时，每层存 16,384 个完整小块摘要、1,024 个完整大块摘要。门只决定本次查询是否展开，摘要与原文 K/V 随上下文保留。近窗始终可见；跨近窗边界的小块可参选，精读时排除重复位置。大块还未完全进入旧历史时，本次粗筛只对其中有资格的小块求均值。路由使用旋转前的内容 Q/K，原文 attention 使用按绝对位置旋转的 Q/K。[主干](shiyan2/model.py) · [路由与缓存](shiyan2/routing.py)

## 门如何学习

每层各有两个可学习的标量偏置，初始为 −1。相关性为查询头均值与摘要键的余弦相似度乘以头宽的平方根。Q/K 投影及偏置一起学习。推理直接执行二元判定，无排序、配额、固定展开比例或 512-token 读量上限。门可以全开或全关。全开读取全部历史；全关时仍有大块摘要和最近窗口。

**预训练使用软门，部署使用硬门。** 对相关性加上本层可学偏置得到分数 $z$。软门为 $p=\sigma(z/T)$。对于旧 token，把它所属大块和小块的两个 log 门值加到原文注意力分数上，再与最近 64 个 token 共同做 softmax。近期 token 的门权重为 1，未来位置始终屏蔽。大块摘要仍按同一条因果路径汇入本层。训练时所有可见候选都参与计算，下一词交叉熵能直接对两级门以及 Q/K 投影求导。首轮在 2K 长度使用分片的稠密计算。

训练目标为下一词交叉熵加 **0.01 × 预计读取成本**。对每个可见小块，一个大块门概率对应一次可能的小块打分，两门概率乘积乘上该块落在近窗之外的 token 数，对应预计的精读量。按有监督目标位置上的全开成本归一化，六层取平均。系数是首轮实验默认值。硬门直接使用 $z>0$，各层独立决定展开数量。

默认温度前半程保持 **1.0**，后半程线性降至 **0.25**，进度按优化器更新次数计算。checkpoint 保存当前温度，续训沿恢复的优化步继续退火。同一训练计划下重启不会从头升温。旧版教师辅助项的 checkpoint 仍可加载，继续预训练会切换到新目标。

验证日志中，`eval_soft_lm_loss` 与 `eval_hard_lm_loss` 为按有效下一词数加权的交叉熵，`eval_hard_minus_soft` 是切换为部署模式的差值。`eval_random_lm_loss` 用同一模型，对每一层、每一查询均匀无放回抽取与硬门相同数量的旧块。边界块与近窗可能部分重合，块数相同仍可能相差少量旧 token。三种读法共享局部窗口和大块摘要路径。`eval_hard_old_tokens_per_layer_query` 及六个 `eval_hard_read_fraction_layer_*` 记录实际读取的旧 token。长期比较这些指标可同时检查精度、选择性与读量。

## 运行和检查

从本目录执行。输入为无填充的等长 token ID，模型用当前位置的 logits 预测下一个位置的 label，支持用 -100 忽略目标。训练输出分别提供总损失、语言模型损失和路由损失。

```python
import torch
from shiyan2 import Shiyan2ForCausalLM

model = Shiyan2ForCausalLM()
ids = torch.randint(model.config.vocab_size, (1, 320))
out = model(ids, labels=ids)
out.loss.backward()
model.eval()
with torch.inference_mode():
    prefix = model(ids, use_cache=True)  # logits: [batch, 1, vocab_size]
    next_id = prefix.logits[:, -1].argmax(-1, keepdim=True)
    step = model(next_id, past=prefix.cache, use_cache=True, trace_routing=True)
    print([rows.size(0) for rows in step.opened_blocks])
```

生成时，`eval()` 下无 labels 且使用 `use_cache=True`，预填充与后续分段追加只对本次输入的最后一个位置做最终 RMSNorm 和词表投影。全部输入位置仍参与六层计算并写入缓存。要同时获得缓存和每个位置的词表分数，可传 `last_logit_only=False`。带 labels 的训练和验证默认返回完整 logits。

`trace_routing=True` 逐层返回选中的小块，每行包含批次索引、从零计的绝对查询位置和小块编号。已知证据 token 的编号整除 16 即为证据块编号。`full_readout=True` 在六层中均保留大块摘要路径，并使 token attention 可读所有因果位置，可用同一份权重比较选块损失及端到端延迟。

```sh
python -m unittest discover -s tests -v
python benchmarks/layerwise_decode.py --length 262144 --runs 7
python benchmarks/prefill_memory.py --checkpoint "$CHECKPOINT" --lengths 2048 8192 32768 262144
```

测试包含独立逐查询稠密参考、未来不可见、缓存分段与整段对齐、全开与全关、下一词损失直接传回两级门、软门权重与读量的独立数值对照、随机回读块数对齐、一次读取超过 512 个旧 token、BF16 和 256K 合成历史的最后一步。256K 测速使用随机初始化和合成缓存，覆盖六层的一次解码及缓存追加。整段 256K 的预填充显存另见下文。256K 训练与任务质量仍待验证。六层各存一份原文 KV，在 batch 1、BF16、256K 长度下仅原文 KV 就占 384 MiB。当前参考实现追加缓存使用张量拼接，批量选块按每组查询中的最大读量填充。

本机 Mac mini CPU 的一次对照使用四线程、FP32、batch 1，在 262,143 个合成历史位置之后追加一个 token。交替执行，预热两轮，七轮中位数为逐层门控 **39.54 ms**、同权重六层全读 **208.32 ms**。这一查询的六层分别展开 613、695、680、648、688、703 个旧块。默认尺寸在真实计算的 2,048-token 随机输入上，整段和缓存追加最后一个 token 的 logits 最大绝对差为 0.00000304。

## 单次生成预填充显存

在 RTX 5090 上使用两步软门训练所得的 checkpoint、PyTorch 2.8.0+cu128、BF16、batch 1、硬门与 `inference_mode()`。每个长度使用相同权重和相同随机 token ID 从空缓存计算整个前缀，两种模式均返回完整缓存。表中“返回时”包含模型、输入、缓存与输出，“峰值”取整次 forward 的 `torch.cuda.max_memory_allocated()`。单位均为 MiB。CUDA 上下文与分配器预留但空闲的显存不计入。

| 前缀长度 | 返回时，全部 logits | 返回时，末位 logits | 峰值，全部 logits | 峰值，末位 logits |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 160.27 | 96.30 | 167.28 | 167.28 |
| 8,192 | 361.91 | 105.94 | 389.97 | 389.97 |
| 32,768 | 1,168.49 | 144.52 | 1,280.74 | 1,280.74 |
| 262,144 | 8,696.55 | 504.58 | 9,594.55 | 9,594.55 |

四个长度下新旧末位 logits 的 BF16 最大绝对差均为 0。256K 时输出张量从 8 GiB 缩至 32 KiB，返回时少占 8,191.97 MiB；整次 forward 的峰值仍为 9.37 GiB。另在 8K 采样，累计峰值在最后一层 FFN 从 387.84 MiB 升至 389.97 MiB，随后直到返回均保持该值。

上一版只在末端回读一次，保留独立的模型入口、旧测试和速度记录。旧 checkpoint 和缓存应搭配旧入口使用。[末端回读与 Top-4／Top-p 对照](final-readout.md) · [其他架构草案](alternatives.md)
