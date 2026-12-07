# Shiyan 3D

Shiyan 3D 研究从 1–8 张同一物体的照片重建网格和材质。冻结的图片基线使用 42.43M 参数的几何模型，支持导出带 PBR 贴图的 GLB 和带顶点基础色的 OBJ。仓库也保留独立的图文 Triplane 实验。

- [训练、数据制备和推理指南](../../docs/shiyan-3d.md)
- [冻结基线、评测与实验归档](../../experiments/shiyan-3d-scale/BASELINE.md)
- [冻结配置及权重校验值](../../configs/shiyan-3d-frozen-1100.json)
- [冻结基线推理入口](../../experiments/shiyan-3d-scale/reconstruct_frozen.py)
- [训练与推理实现](three_d/)
