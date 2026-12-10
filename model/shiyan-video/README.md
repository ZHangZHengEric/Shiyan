# Shiyan Video

当前视觉模型采用 2048 维条件和连续速度头，每块保留一份初始噪声，最终网格直接解码。正式结构与实验口径见[模型设计](../../docs/shiyan-video.md)和[实验记录](../../docs/experiments/shiyan-video/README.md)。

## 早期基底头原型

Shiyan Video 的早期配置是带声视频的块级自回归原型。主干为 16 层、宽度 1,024 的因果 MoE Transformer，每层从 16 个 SwiGLU 专家中选 2 个。默认使用混合因果注意力、连续音视频潜变量和主干输入侧的随机变量。

### 分辨率与流式生成

24 fps 下，每块固定为 4 帧和 4,000 个 24 kHz 单声道采样点，时长精确为 1/6 秒。帧和音频采样按数量对齐。整段生成使用同一个输出档位。

支持自适应分辨率的流匹配检查点可用 `generate --size WIDTH HEIGHT` 指定精确输出尺寸，适用于横屏、竖屏、方形和其他画幅。同一套编解码权重将边缘补齐到步幅 16，解码后裁回指定尺寸。宽高与潜变量网格作为条件传给时间主干，每块仍占一个主干位置。

`generate --aspect auto` 有参考媒体时沿用其显示宽高，包含旋转元数据。纯文生视频时，主干在生成首块前从常见规格中选择一个。同一条视频在所有块中沿用该规格。自动选择对提示词的响应需要用带文本的视频训练。

旧固定分辨率检查点使用下列档位。

| 画幅 | 基础输出（宽×高） | 原生输出（宽×高） | 潜在网格（高×宽） |
| --- | --- | --- | --- |
| 横屏 | 256×144 | 512×288 | 18×32 |
| 竖屏 | 144×256 | 288×512 | 32×18 |
| 方屏 | 192×192 | 384×384 | 24×24 |

早期基底头配置中，文字、视觉、音频分别编码。文字前缀用词嵌入，首个前缀位置携带画幅条件。每个视觉块有两个潜在时间位置，每个格点 512 维。块编码器固定按空间位置汇聚 8 个分区，横屏和方屏使用 2 行 4 列，竖屏使用 4 行 2 列。分区特征按行列顺序拼接成 768 维视觉向量，再与音频特征及音轨标记合成一个 1,024 维主干 token。视觉头使用三种等面积画幅共用的 32 个基底，按画幅重排空间网格。

主干第 1、5、9、13 层使用全局因果注意力，其余 12 层使用最近 64 个位置的局部因果注意力，包含当前位置。全局层保留完整 KV。局部层保留最近 63 个已处理位置，训练计算局部注意力时按小块限制查询和键的范围。每一步复用 KV，依次生成下一块。首块可复用提示前缀末端的前向。

视频序列使用 Shiyan tokenizer 的 `<|vision_start|><|video|>` 开头和 `<|vision_end|>` 结尾。首块由 `<|video|>` 位置预测，后续块由上一块的位置预测。训练仅在遇到真实的视频结尾时监督结束标记。流式生成 API 仍由调用者指定块数。

预测视频块时，4 维随机变量先用可学习的线性层投影到 1,024 维，再乘以门控并加到当前输入嵌入。门控的参数参与训练，每个位置的实际门值由当前嵌入计算。这个残差沿用当前序列位置和历史 KV。训练时从由当前输入和目标块参数化的后验采样，通过 KL 约束接近标准正态先验。推理从标准正态采样，温度为 0 时关闭输入随机分支。

当前隐藏状态同时送往视觉头和音频头。视觉头展开 32 个基底，再用当前隐藏状态和坐标对每个空间位置补充局部残差。音频头保留四个可采样混合分量。输出潜变量一路解码播放，一路回填块编码器。

视觉编解码器在原生画面上使用步幅 16 的空间变换与可训练卷积残差。4 帧每两帧打包为一个时间位置，流式解码保留前块的时间卷积状态。基础输出在原生解码后缩小一半。音频在 24 kHz 下每块 4,000 采样点，编码成两个连续位置。

`ShiyanVideo.generate()` 逐块返回 RGB 和 PCM 张量，调用者可立即排入播放缓冲。CLI 的 `generate` 适配器收集这些块并封装为 MP4。首版支持用参考图或一小段参考视频初始化，参考媒体本身不计入生成时长。

## 自监督训练

将视频与音轨解封装，在目标画幅下等比例缩放后统一裁切，按 24 fps、24 kHz 重新对齐。原生画面降采样作为基础输出的监督。尾部补齐固定块，像素与波形损失使用有效位置掩码。缺失音轨时关闭音频似然和重建监督。音频单独训练时使用缺失视觉的标记。纯文本使用下一词表 token 交叉熵。

1. `codec` 用真实素材训练因果视觉和音频编解码。逐帧用 RGB L1，水平方向和垂直方向的目标尺寸由档位确定。相邻帧的差分跟真值对齐，跨块边界也参与计算。音频用波形 L1 和多分辨率 STFT。
2. `generator` 固定编码器，用真实历史块预测下一块。损失包括音视频连续潜变量似然、视频随机变量的 KL 项和真实视频结尾的词表交叉熵。
3. `joint` 保留潜变量似然，再将与真值匹配的成分均值接到因果解码器，画面与波形损失回传到主干和输出 head。可通过 `--perceptual` 提供冻结的 TorchScript RGB 特征提取器，启用高分辨率感知损失。

## 运行

在仓库根目录执行。需要 PyTorch、NumPy，文本提示还需要 Tokenizers 和兼容的 tokenizer JSON。读取媒体和写 MP4 需要 FFmpeg 与 FFprobe。

```bash
python model/shiyan-video/video.py --device cuda --dtype bfloat16 bench
python -m unittest discover -s model/shiyan-video -p test_video.py -v
```

下列命令使用小模型跑通训练和导出。省略 `--small` 可新建完整配置。训练需要自行提供素材和足够的训练步数。

```bash
python model/shiyan-video/video.py --small train --stage codec \
  --clips input.mp4 --steps 100 --output codec.pt
python model/shiyan-video/video.py --checkpoint codec.pt train --stage generator \
  --clips input.mp4 --steps 100 --output generator.pt
python model/shiyan-video/video.py --checkpoint generator.pt train --stage joint \
  --clips input.mp4 --steps 100 --output joint.pt
python model/shiyan-video/video.py --checkpoint joint.pt generate \
  --reference reference.png --aspect portrait --high --output portrait.mp4
```

训练和生成支持 `--video-only`。使用参考图生成时可用 `--seed` 设置随机种子，使用 `--temperature` 设置采样温度。早期 CLI 保存的未标版本 checkpoint 按旧版架构加载。先前的块级单方向扰动 checkpoint 保持其原有采样行为。

## IKEA ASM 纯视觉试跑

从 [IKEA ASM 项目](https://ikeaasm.github.io/) 的研究素材中使用 LACK 小边桌 `dev3` 俯视 RGB。归档清点读取 AVI 的时间戳信息，将可用帧数换算到 24 fps。清单在源录像层面分组，必要时裁短各组最后分配的录像，精确得到训练 90 分钟和验证 15 分钟。

```bash
python model/shiyan-video/prepare_ikea.py lack-top-dev3.tar lack-data
python model/shiyan-video/pretrain_visual.py --manifest lack-data/manifest.json \
  --output run-100 --blocks 64 --steps 100
```

训练需要 CUDA、PyAV、Pillow 和 `swanlab[dashboard]`。正式 MoE 使用 BF16 训练，视觉编解码器固定。潜变量损失覆盖整个训练窗口，像素监督抽取两个相邻目标块，并用前一块预热解码状态。SwanLab 以本地模式记录速度、显存、损失和验证 GIF，检查点、原尺寸 MP4 与逐步 JSONL 留在运行目录。

使用 `--epochs 20` 按轮训练。每轮覆盖清单内的所有训练块，窗口之间最多带入两个已经看过的上下文块。默认 `--grad-accum 4`，逐个窗口前向和反传，累积四个窗口后更新一次。SwanLab 横轴仍按已读窗口计数，`train/optimizer_updates` 单独记录参数更新次数，`train/epoch_progress` 显示带小数的轮次。每轮结束保存可恢复的检查点，可对同一输出目录使用 `--resume`。使用 `--online-curves --run-id ID` 时，SwanLab 线上只记录数值训练曲线，验证样片和验证结果保留在本地。

可以通过 `--frame-cache` 保存并复用解码后的 RGB 帧。默认在前 100 次优化器更新内将学习率线性升到 `2e-4`，由 `--warmup-updates` 和 `--learning-rate` 配置。正常恢复会延续原 warmup，`--resume --restart-warmup` 从恢复点重新爬升。SwanLab 的 `train/learning_rate` 记录本次梯度累积组实际使用的学习率。

当前入口每个窗口只读取一条录像，尾部窗口可以短于 64 个视频块。多段录像打包到固定长度时，序列采用 `… 音视频块 <|vision_end|> <|vision_start|> <|video|> 音视频块 …`。主干保留跨段的因果注意力，`<|vision_start|>` 表示新视频。每段独立录像重置编解码器的时域状态，帧间差分损失只覆盖录像内部的相邻帧。词表标记使用交叉熵，`<|video|>` 位置预测新视频的第一个连续块。

使用 `pretrain_packed.py` 启用固定长度的端到端训练。新版默认使用 RoPE 和 1,024 个主干位置，逐轮打乱录像，预取线程通过默认四个 CPU 解码 worker 直接从原片准备输入。`--frame-cache` 可以显式启用磁盘 RGB 缓存。跨 pack 保留一个真实左侧 token 作为上下文，最后一包的补齐内容不计入监督。每个真实视频目标都解码为画面。编码和解码使用分块重算控制显存，主干仍一次处理全部位置。

简化训练使用 `--pixel-only`。总损失为 `pixel_l1 + 0.5 * codec_reconstruction_l1 + boundary_loss`。该配置跳过时序、低分辨率像素、潜变量似然和 KL 损失，关闭训练时读取目标块的随机输入支路。启动独立对照时，用 `--init-checkpoint` 加载起点权重。恢复简化训练时继续指定 `--pixel-only`。

使用 `--pixel-only --visual-head regional` 选择区域视觉头。主干每次输出一个块的隐藏向量，视觉头并行投影成 8 个区域向量，再展开成连续视觉网格。横屏的网格为 `18×32×1024`，每格包含 4 帧的特征，沿用因果视频解码器。使用旧基底检查点初始化时，共享权重从检查点加载，区域视觉头随机初始化。

使用 `--visual-head flow --codec-checkpoint PATH` 启动 2048 维主干的端到端流匹配训练。它从检查点初始化编解码器，主干和视觉头随机初始化。视觉头先在 `6×8` 粗网格做两层全局注意力，再用残差卷积更新细网格。可选首图以空间网格输入视觉头。损失包含流匹配、预测画面 L1、编解码重建 L1 和标记交叉熵。每 16 次优化器更新同步验证和保存，可用 `--eval-steps` 覆盖。验证使用一张未见录像的首图和固定种子做自由续写。

新的 `--visual-head flow` packed 训练默认保留每段原片的显示宽高，不同尺寸的块可拼入同一条主干序列。尺寸预测在视频开始处单独监督，视觉损失沿用原配方。清单可提供 `text_ids`，也可以用 `--tokenizer` 将 `caption` 转成 Shiyan 文本 token。用 `--init-checkpoint PATH` 从旧流匹配权重初始化自适应版本。要复现旧统一尺寸入口，可指定 `--fixed-resolution`。恢复已有训练时默认沿用检查点里的分辨率模式。

新建 flow 视觉头使用速度预测。每块只采一份初始噪声，所有求解步共享它。速度头按流时间插值一组可学习的逐通道权重，将初始噪声加入速度预测，再用 Euler 积分得到送入解码器的网格。训练时监督真实速度，并对还原出的画面计算像素损失。

视觉头训练有 25% 的概率从纯噪声开始（`t = 0`），其余按 `[0, 1)` 均匀采样。CUDA BF16 的流匹配 packed 训练默认编译融合视频编解码器的三帧滤波，需要 PyTorch 编译所用的 C 编译器和匹配的 Python 开发头文件。`--no-fused-video-time-filter` 可切回原 Conv3d，沿用同一检查点。

新建 flow 训练默认把最近一块的空间网格接到视觉头。训练使用上一块真值网格，流式推理使用最近生成的网格，起始参考块也可提供初始网格。解码器仍沿用两帧因果状态。用 `--init-checkpoint PATH` 可从旧权重启用这条直连，新增投影的权重初始化为零。用 `--resume` 恢复时沿用检查点的结构。

`Config.flow_video()` 是 2048 维 MoE、24 fps、每块四帧的自适应 flow 配置。新建 flow 训练默认启用 `--flow-spatial-attention`。视觉头的 6×8 粗网格在展开细网格前，可交叉读取参考图片、已知视频块和已经生成的视频块。推理可用 `model.generate(..., reference_images=[image_a, image_b])` 传入不同尺寸的独立参考图编码块，`reference` 按时序提供已知的起始视频块。空间 K/V 按块追加，训练时掩码挡住当前和未来的目标块。当前 packed 训练语料使用单首图和同段视频的真实历史。旧检查点直接恢复时沿用其原结构，用 `--init-checkpoint PATH` 可创建启用这条路径的新训练。

参考媒体的空间网格直接进入 prefill。视频仅作参考时传入 `continue_reference=False`（CLI 使用 `--reference-only`），不会初始化解码器状态。需要接着已知视频续写时，细节解码器只从末块最后两帧的潜变量建立因果状态，音频状态同样取自末块。参考媒体的画面和声音不计入生成输出。

实验参数 `--flow-cnn-spatial-layer 8` 在第 8 个残差卷积块之后加一次空间注意力，默认关闭。CNN 查询复用粗网格注意力的空间 K/V 缓存和因果掩码。多步采样中每次流速更新都会执行该层。

多卡 packed 训练用 `torchrun --standalone --nproc-per-node=4` 启动。默认使用 DDP，安装 DeepSpeed 后可以指定 `--deepspeed-zero2 --grad-accum 1`。每个 rank 每次处理一个独立的包，四卡加总为四包一次更新，只有 rank 0 写日志和运行评估。ZeRO-2 的优化器分片位于输出目录的 `deepspeed/`，恢复时需要分片和主检查点，卡数需与保存时一致。

`--async-frame-prefetch` 可将下一包帧放入页锁定内存，并在独立 CUDA stream 上搬到本地 GPU。前向在帧就绪后读取，当前包与下一包同时驻留时会多占一包帧的显存。

`train/true_history_psnr` 从每个实际训练包取至多 4 个连续目标块。它沿用真实主干历史，以纯噪声做一步生成，并按优化器更新汇总像素均方误差后计算 PSNR。`eval/true_history_psnr` 仍使用独立验证录像。

使用 `--grad-accum 4` 和 `--warmup-updates 16` 时，IKEA 训练集每轮完整覆盖 32,400 个视频块，使用 32 个 pack、8 次优化器更新。SwanLab 横轴以优化器更新计数，每个完整 batch 是 4,096 个主干位置。`--eval-steps 64` 每 64 次优化器更新同步保存检查点和评估。数值指标记录在 `eval/` 下，验证样片保留在运行目录。

## 旧版 7 号卡测速

以下记录对应旧版基础解码加超分架构。RTX 5090、PyTorch 2.8.0 + CUDA 12.8、BF16、完整 986,683,905 参数、单请求、32 个提示 token、2 次预热、7 次测量。时间取中位数，包含提示词预填充、采样、回填、两路解码和每块输出传回 CPU。MP4 编码、网络传输和播放器缓冲另计。

| 画幅 | 基础版首块 | 基础版生成 2 秒 | 超分版首块 | 超分版生成 2 秒 |
| --- | ---: | ---: | ---: | ---: |
| 横屏 | 31.47 ms | 218.63 ms | 31.75 ms | 223.39 ms |
| 竖屏 | 31.18 ms | 217.91 ms | 31.63 ms | 220.66 ms |
| 方屏 | 31.53 ms | 216.56 ms | 32.04 ms | 221.37 ms |

PyTorch 峰值分配约 1,898–1,955 MiB。基础版的设计目标是 1 秒以内生成 2 秒，超分版单独报告耗时。随机权重测速验证这套计算路径的吞吐，后续单独评估训练后画质、音画同步、长视频稳定性和浏览器首帧延迟。
