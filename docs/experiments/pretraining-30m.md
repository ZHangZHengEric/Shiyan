# 30M token 双卡预训练对照

按以下步骤从公开原始数据复现 **30M token 双卡预训练**。[模型配置](../../configs/model-44m.json)为 44.58M 参数、9 层 512-token 滑窗加 3 层全局注意力。

## 环境

在含 `packed_sliding_flex` 的仓库版本根目录执行。参考环境为 Linux、两张 RTX 5090、Python 3.10.12 和 NVIDIA 驱动 610.57.04。首次编译滑窗内核需要 GCC、匹配的 Python 开发头文件和 NVIDIA 驱动库。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[train]' \
  transformers==4.57.6 tokenizers==0.22.2 datasets==4.8.5 pyarrow==25.0.1 \
  triton==3.4.0 accelerate==1.15.0 deepspeed==0.19.9 swanlab==0.10.6
```

数据制备参考环境使用 PyArrow 23.0.1，训练环境使用 25.0.1。按产物 SHA-256 确认制备结果。

## 1. 下载原始语料

[分片清单](../pretraining-sources.tsv)锁定 revision 与 SHA-256。试跑只用 `pilot` 的 14 个分片（18.60 GB），来自 [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) 和 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。单独存放，保持抽样顺序。网页语料按数据卡标注 ODC-By 1.0 和 Common Crawl 使用条款，[Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)标注 CC BY-SA 3.0 和 GFDL。

```bash
# 在 Bash 中执行。扩容下载时将 SCOPE 改为 all，RAW 改用独立的 data/raw-expanded。
set -euo pipefail
SCOPE=pilot
RAW=data/raw-pilot
while IFS=$'\t' read -r subset language repo revision source local_path bytes sha; do
  [[ "$subset" == set ]] && continue
  [[ "$SCOPE" == all || "$subset" == pilot ]] || continue
  file="$RAW/$local_path"
  mkdir -p "$(dirname "$file")"
  if [[ ! -f "$file" ]]; then
    url="https://huggingface.co/datasets/$repo/resolve/$revision/$source"
    if [[ ! -f "$file.part" || "$(wc -c < "$file.part")" -ne "$bytes" ]]; then
      curl -fLSs -C - -o "$file.part" "$url"
    fi
    printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c -
    mv "$file.part" "$file"
  else
    printf '%s  %s\n' "$sha" "$file" | sha256sum -c -
  fi
done < docs/pretraining-sources.tsv
```

## 2. 训练分词器并制备 30M 数据

先抽取 1 GiB 正文训练 16,384 词 BPE，再用同一分词器抽取 30M 正文 token，目标中文 75%、英文 25%。脚本清洗、去重并按文档哈希分出训练和验证集。输出目录须尚未创建。

```bash
python scripts/corpus/prepare_pretrain.py --raw-dir data/raw-pilot \
  --sample-mib 1024 --output-dir runs/tokenizer-sample-v1
bash scripts/train_tokenizer.sh --input runs/tokenizer-sample-v1/train.jsonl \
  --eval-input runs/tokenizer-sample-v1/validation.jsonl \
  --output-dir runs/tokenizer-v1 --vocab-size 16384 \
  --min-frequency 8 --min-documents 2 --max-token-bytes 24
python scripts/corpus/prepare_pretrain.py --raw-dir data/raw-pilot \
  --tokenizer runs/tokenizer-v1 --train-tokens 30000000 \
  --output-dir runs/pretrain-v1-30m
```

用 `tokenizer_audit.json` 检查词表和训练验证重叠。[分语言审计命令](../guides/training.md#数据)见训练指南。用以下哈希核对产物。

```bash
sha256sum -c <<'SHA'
d78064363d244ac891ea543d759feffd0dcbcc8f4e3113c2ac0a155ba5433035  runs/tokenizer-v1/tokenizer.json
2920e1fc4740c7461f61753a522067d003da7ee27c20e18248bd068a635abf81  runs/tokenizer-v1/tokenizer_config.json
ab25be5d251ad88f584d7499718649916e80e24910b90cc65f7c41a2f9baaf50  runs/tokenizer-v1/chat_template.jinja
cca950f64ef888e6307592bebceb036459e6be5f1b5f6afc9f1e2298b4ead857  runs/pretrain-v1-30m/train.jsonl
b1042318352979abea2181ff1bea11d9a57b4df7e7f2d9adfd87468e7c5d7c02  runs/pretrain-v1-30m/validation.jsonl
SHA
```

## 3. 双卡预训练

换成本机两张空闲卡，两组共用数据、缓存和种子。参考机器跨 NUMA，因此两组都禁用 NCCL P2P。BF16 和 DeepSpeed ZeRO-2 由脚本配置。每次完整更新是 **1,048,576 token**（2 卡 × microbatch 8 × 累积 32 × 2,048）。

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,6 NPROC_PER_NODE=2
export NCCL_P2P_DISABLE=1 HF_HUB_OFFLINE=1 SHIYAN_REPORT_TO=none
export HF_DATASETS_CACHE="$PWD/runs/cache/datasets"
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/cache/inductor"
DATA=runs/pretrain-v1-30m
RESULT=runs/2k-attention-ab

run_arm() (
  backend=$1
  out="$RESULT/$backend"
  mkdir -p "$out"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
    --query-gpu=timestamp,index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits -lms 250 > "$out/gpu.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  start=$(date +%s)
  PYTHONUNBUFFERED=1 bash scripts/pretrain.sh \
    --tokenizer_dir runs/tokenizer-v1 --train_file "$DATA/train.jsonl" \
    --validation_file "$DATA/validation.jsonl" --output_dir "$out/model" \
    --attention_backend "$backend" --max_seq_length 2048 \
    --gradient_checkpointing false --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 32 --per_device_eval_batch_size 4 \
    --dataloader_num_workers 2 --dataloader_persistent_workers true \
    --num_train_epochs 1 --logging_steps 1 --include_num_input_tokens_seen true \
    --eval_strategy epoch --eval_on_start true --learning_rate 0.0003 \
    --lr_scheduler_type cosine --warmup_ratio 0.03 --disable_tqdm true \
    --seed 44 --save_strategy no 2>&1 |
    python -u -c 'import sys,time
for line in sys.stdin:
    print(f"{time.time():.3f} {line}", end="")' | tee "$out/train.log"
  printf '%s\n' "$(( $(date +%s) - start ))" > "$out/wall_seconds"
)

run_arm sdpa
run_arm packed_sliding_flex
```

参考运行共有 14,679 个训练块、296 个验证块，均无 padding。双卡补齐后累计处理 30,081,024 个位置。稳态吞吐取第 3→28 步的 token 差除以时间差，显存取每卡采样峰值。下表为原 2K 缓存已构建时的参考值。

| 实测指标 | SDPA | 优化滑窗 |
| --- | ---: | ---: |
| 双卡稳态吞吐 | 304,168 token/s | 362,047 token/s（+19.0%） |
| 每卡峰值显存 | 10,776 MiB | 9,978 MiB |
| 端到端耗时，已有 Arrow 缓存 | 114 秒 | 107 秒 |
| 训练日志最终验证 loss | 8.041816 | 8.041806 |
| 两份最终权重统一用 SDPA 复评 | 8.041804 | 8.041791 |

统一复评使用同一验证集、BF16 和 SDPA，关闭 KV 缓存，按有效移位标签数加权。

[扩量语料与正式预训练计划](../guides/pretraining-corpus.md)
