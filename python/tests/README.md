# 测试索引

在项目根目录运行 `D:\Anaconda\envs\cad_graph_env\python.exe -B -m unittest discover -s python/tests -q`。

| 范围 | 主要测试 |
|---|---|
| 数据与划分 | `test_dataset_100.py`、`test_repartition_dataset.py`、`test_replay_data.py`、`test_training_dataset_scope.py` |
| 图与训练 | `test_local_training.py`、`test_edge_direction.py`、`test_window_features.py`、`test_train_scratch.py`、`test_geometry_skip_ablation.py`、`test_train_long.py`、`test_source_sampling.py` |
| 推理与模型 | `test_prediction_io.py`、`test_raw_inference.py`、`test_improved_three_class.py`、`test_three_class_refinement.py`、`test_recognition_experiment.py` |
| CAD 与几何 | `test_rivet_injection.py`、`test_split_window_support.py`、`test_surface_partitions.py`、`test_g280_rebuild_geometry.py`、`test_boundary_representation.py` |
| 查看与入口 | `test_visualize_cad_targets.py`、`test_command_retirement.py`、`test_project_layout.py` |

测试文件保持平铺以便 unittest 自动发现；部分测试共享同目录的几何和图数据构造辅助函数。通用三集合输入的隔离校验测试仍保留，它不代表正式数据中存在验证集。早期 60/15/25 固定分配和 17/8 对照实验专用测试随已退役流程移除。

外观特征编辑的保护检查由 `test_surface_partitions.py`、`test_cosmetic_validation.py` 和 `test_cosmetic_safety_geometry.py` 覆盖：混合候选中保留孤立壳体，检查 STEP 导出回读，并验证无体积变化时也能发现无关曲面的丢失。原生 CLI 测试可通过 `COSMETIC_REMOVAL_DETECTOR` 指定独立构建。
