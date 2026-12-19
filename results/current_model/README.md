# 当前模型与实验记录

当前 CAD 输出以 `cad_latest.json` 指向的 CAD-v10 记录为准。25 架飞机共执行 25 次三分类推理。701 个外观候选面全部完成映射，最终 STEP 的 DATA 段与 CAD-v9 逐架一致。详见[复算说明](../single_pass_batch_20261219/README.md)和[逐架结果](../single_pass_batch_20261219/per_model.csv)。

`mesh_latest.json` 记录 CAD-v10 的 25 架飞机网格完成情况，22 架完成配对。`followup` 指向这 22 架的[串行复算](../single_pass_serial_20261219/README.md)。D/45 每端三次取中位数，按飞机等权平均后表面网格生成耗时下降 7.40%。D/65 每端一次，用于分辨率对比。详见[逐架计时表](../single_pass_serial_20261219/timing_by_aircraft.csv)。

[几何偏差](../single_pass_serial_20261219/geometry_aggregate.json)按本轮 25 架飞机的原始和最终 STEP 重新计算。`results/paper_evidence_completion_20261214` 保留扩展铆钉评估、训练预算和损失消融、固定划分下的三随机种子结果及历史记录。参考 NNConv 权重不变，补充模型未用于选择 CAD 输出。

历史 CAD-v8、2026-12-12 和早期 OCC 网格记录保留为历史证据。网格生成计时不包含 CAD 编辑或完整准备过程。原生几何距离来自有限采样，不代表连续曲面的误差上界或 CFD 保真度验收。

本目录下的 `cad/` 和 `end_to_end_25_summary.*` 属于历史 CAD-v5。保留了结果记录及绘图清单引用的 8 份最终 STEP。其他旧 STEP 可从 Git LFS 提交 `f9c8814` 按原路径恢复。当前整批 STEP 位于 [CAD-v10 目录](../single_pass_batch_20261219/cad/)。
