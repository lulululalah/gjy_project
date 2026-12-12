# 当前模型

唯一默认模型为 [final_detection_model](final_detection_model/README.md)：训练75、测试25，随机初始化200轮。

模型不使用原始几何直连：46维节点属性和6维边属性进入四层局部GNN，最终64维表示送入192维适配层和三分类输出，共291,143个参数。预测直接使用softmax argmax。

- `model.pth`、`stats.npz`、`manifest.json`：正式权重、归一化和输入绑定。
- `training_record/`：配置、协议、训练曲线、计时及初始权重。
- `evaluation/`：逐面预测、逐机指标和测试汇总。
- `acceptance/`：用户选用、运行复核和表示检查的适用范围。
- `input_record/`、`source_snapshot/`：训练时输入和源码快照。

默认训练关闭几何直连；只有显式使用`--geometry-skip`才启用该对照分支。单种子消融记录位于`work/geometry_skip_ablation_seed123_20261211/`（相对于项目根目录），其中with_skip_reference仅作为冻结对照记录，原始清单路径按当时运行位置保留。
