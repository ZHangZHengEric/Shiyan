# Shiyan 3D Mesh 自编码试验

用原始 GLB 的几何验证解码器能否还原低面数网格。编码器为每个输入顶点和三角面各生成一个潜变量，解码器并行预测顶点位置和三角面角点，再把角点指派给预测的顶点。顶点和面槽数量由输入网格提供。训练时只有圆桌 GLB 参与更新，另一件 GLB 用于验证。

```bash
PYTHONPATH=. python experiments/shiyan-3d-mesh-ae/run.py \
  --train /data/B075Z8FV7N.glb \
  --held-out /data/B07DBB1GQW.glb \
  --output runs/shiyan-3d-mesh-ae \
  --steps 7000
```

`*-predicted.glb` 和 `*-predicted.obj` 是几何解码原样输出。`*-oracle-connectivity.glb` 是使用同一组预测顶点与原件面索引的诊断对照。`metrics.json` 记录面连接、边界边、退化面、法线和点位误差。面槽准确率要求三个有序索引都与输入一致。采样表面距离有采样噪声，报告同时给出原件对原件的采样基线。

现有的 Shiyan 3D 材质检查点可从图片预测基础色、粗糙度和金属度，探针将它们烘焙到指定网格的 GLB 中，并分别测量图像编码和 UV／PBR 导出时间。

```bash
PYTHONPATH=. python experiments/shiyan-3d-mesh-ae/material_probe.py \
  --mesh runs/shiyan-3d-mesh-ae/train-predicted.glb \
  --reference /data/B075Z8FV7N.glb \
  --checkpoint /checkpoints/dense-500.pt \
  --images /data/views/input-*.png
```

这个试验的几何编码器输入是 GLB。图像编码与材质预测使用上一轮检查点，图像到网格潜变量的生成仍待训练。
