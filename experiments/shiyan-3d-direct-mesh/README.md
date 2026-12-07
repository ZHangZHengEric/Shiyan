# 直接网格过拟合对照

这条实验路径用于验证已知训练资产能否由图片端到端导出可用 OBJ。每个训练资产有一个可训练的网格槽位。解码器从随机值学习顶点位置、顶点基础色，以及每个面角点的顶点索引。索引用二进制 logits 训练，解码时还原为整数。

RGB 编码器用不同视角学习物体分类。推理时平均各视角的分类 logits，按预测类别读取对应的**已训练模型参数**。该检查点按已知资产记忆几何，资产数量和每个槽位的面／顶点数量由训练集确定。推理只加载图片和模型检查点。OBJ 直接写出模型预测的顶点和面，附带顶点颜色与法线。

```bash
export PYTHONPATH=.
experiment=experiments/shiyan-3d-direct-mesh

python "$experiment/render_views.py" --dataset runs/3d/data --output views
python "$experiment/train.py" geometry --dataset runs/3d/data --output geometry.pt
python "$experiment/train.py" images --views views --output images.pt
python "$experiment/certify_views.py" --views views --images images.pt \
  --output certified-images.pt --report training-view-check.json
python "$experiment/predict.py" evaluate --geometry geometry.pt --images certified-images.pt \
  --views views --output evaluation
python "$experiment/predict.py" generate --checkpoint evaluation/model.pt \
  --device cpu --image input-1.png --image input-2.png --output prediction.obj
```

评估用训练资产的原始闭合几何作为参照，对写出后重新加载的 OBJ 检查有效面、朝向和水密性，再用独立的均匀空间探针和近表面探针算占据 IoU，报告两种有效 IoU 的较小值。渲染时单独保留用于选择图片检查点的视角和最终陌生视角。

训练视角认证针对缓存的单张 RGB 图。每张图的正确类别 logits 都高于所有其他类别时，对这些图的任意组合取均值会保持相同的最高分类。陌生照片的精度要独立测量。

识别正确是指预测槽位的资产 ID 与渲染输入照片的原始资产 ID 一致。几何 IoU 则比较预测 OBJ 和参照资产的空间占据，两项指标独立。

用 `python "$experiment/evaluate_appearance.py" --views views --objs evaluation/unseen_eight_views --output appearance.json` 可单独测顶点颜色。脚本在原始 GLB 表面按面积取点，将导出的 OBJ 顶点 RGB 插值到对应位置，与原始基础色比较。该误差衡量基础色还原。
