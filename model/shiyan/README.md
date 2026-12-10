# Shiyan

Shiyan 是 44.58M 参数的中文结构化抽取基线。模型采用 12 层 Decoder，每三层局部滑窗注意力接一层全局注意力。

- [基线设计与评测](../../docs/reference/decoder-only-baseline.md)
- [训练指南](../../docs/guides/training.md)
- [模型配置](../../configs/model-44m.json)

## Shiyan MoE

沿用 dense 的 12 层注意力、RoPE、16,384 词表和归一化。两种配置每 token 的专家中间宽度之和都是 1536。参数量包含共享输入输出权重和路由器。

| 配置 | 专家宽度 | 每层总专家 / 选中数 | 总参数 | 每 token 激活参数 |
|---|---:|---:|---:|---:|
| Top‑1 对照 | 1536 | 10 / 1 | 299,444,224 | 44,640,256 |
| 分组 Top‑2 | 768 | 20 / 2 | 299,505,664 | 44,701,696 |

Top‑1 把每层 dense FFN 复制到该层的每个专家。分组 Top‑2 按中间维度把 FFN 拆成两半，每半复制到一个专家组。每个 token 在两组各选一个专家，输出相加。两种配置都保留 dense 初始前向及 tokenizer，路由器用固定种子初始化。选中专家的前向权重为 1，反向通过亲和度训练路由器。转换后用 `--init_from` 建立新优化器，继续同一条 MoE 训练用 `--resume_from_checkpoint`。

```bash
python -m scripts.upcycle_moe /path/to/dense-checkpoint runs/moe-top1-init
python -m scripts.upcycle_moe /path/to/dense-checkpoint runs/moe-top2-init --experts 20 --expert-groups 2
NPROC_PER_NODE=4 SHIYAN_REPORT_TO=swanlab bash scripts/pretrain_moe.sh \
  /path/to/packed-data /path/to/tokenizer-v1 runs/moe-top2-pilot \
  --init_from runs/moe-top2-init --max_seq_length 8192 --max_steps 1000
```

训练用构建 packed 缓存时的 tokenizer 目录。脚本默认序列长度 8,192、每卡微批 2、梯度累积 16，四卡 DDP 每步 1,048,576 token。转换所用的 dense checkpoint 必须支持 8K。单卡测试能确认显存和 compute 吞吐，正式训练的实际吞吐还包含跨卡同步、全量缓存读取、评估和存盘。

CUDA BF16 训练脚本默认使用 Triton grouped GEMM，把专家分段和计算留在 GPU 上。用 `--moe_expert_backend eager` 可在同一权重上切回原实现做对照。两条路径使用同一种 checkpoint 格式。没有收到 token 的专家在 grouped 路径上得到零梯度，先前的优化器动量仍可能更新这些参数。Flex 和 Triton 首次运行需要本机 C 编译器和 Python 开发头文件。

路由沿用 DeepSeek-V3 的负载偏置思路。路由器为每个 token 计算专家亲和度，每个组取 `sigmoid(score) + expert_bias` 最高的专家。训练用语言模型损失学习亲和度，在每个优化器更新后统计所有微批、所有卡的实际分流量，高负载专家的偏置减 0.001，低负载专家的偏置加 0.001。偏置只影响专家选择，并随 checkpoint 保存。评估和推理使用同样的选择公式，权重和偏置固定。训练和验证 loss 都是语言模型交叉熵。

看板每个训练日志窗口汇总各卡的 `moe/natural_empty_slots`、`moe/dispatched_empty_slots` 和 `moe/supervised_empty_slots`，以及各层最少专家 token 量和最高专家占比。观察连续多个日志窗口内哪些专家缺少监督，以及实际分流是否长期失衡。Dense 与 MoE 用同一起点、同一语料顺序和新增 token 预算对照，分别记录验证 loss、闭卷事实题和抽取盲测，再用实测吞吐换算训练开销。

设计参考 [DeepSeekMoE 的细粒度专家](https://arxiv.org/abs/2401.06066)、[DeepSeek‑V3 的路由负载偏置](https://arxiv.org/html/2412.19437v2)和[细粒度 MoE 的权重转换实验](https://arxiv.org/html/2410.07524v2)。

Python 加载 MoE checkpoint 时，先调用 `shiyan.moe.register_moe()`，再用 `AutoModelForCausalLM.from_pretrained(...)`。
