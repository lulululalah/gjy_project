# Python 目录与使用说明

业务命令统一从项目根目录的 `python/main.py` 进入。环境为 `D:\Anaconda\envs\cad_graph_env\python.exe`，需要 PyTorch、PyG、pythonOCC；论文渲染还需要 Pillow。

| 目录 | 用途 | 主要文件 |
|---|---|---|
| `recognition/` | 图构建、GNN、训练与推理 | `graph.py`、`local.py`、`model.py`、`train*.py`、`predict.py` |
| `dataset/` | 数据校验、整机划分和交换、CSV 保真读写 | `validation.py`、`splits.py`、`swap.py`、`csv_io.py` |
| `annotation/` | 标签初始化、逐面标注与面选择 | `labels.py`、`faces.py` |
| `cad/` | 候选面、铆钉、窗区和 CAD 实验 | `pipeline.py`、`candidates.py`、`rivets.py`、`windows.py`、`surface_partitions.py` |
| `geometry/` | 网格测量和几何比较 | `measure.py`、`gmsh_surface.py` |
| `visualization/` | 交互查看 CAD 与识别结果 | `cad.py`、`predictions.py` |
| `visualization/paper/` | 论文用原生 CAD 渲染 | `render_paper_figures.py`、`render_test_gallery.py`、`render_fig5_brep_pair.py` |
| `tests/` | 数据、识别、CAD 和入口回归测试 | 按功能命名的 `test_*.py` |

`dataset/` 的划分和交换函数只有显式调用才会执行；校验命令只读。已完成的数据组装批处理、早期 17/8 对照实验和停用的图片修饰脚本已移除。

## 常用命令

```powershell
# 核对 100 份数据、哈希及集合隔离
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py verify-data

# 核对正式模型及保存的测试结果
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py predict --verify-only

# 新建推理结果；输出目录必须不存在
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py predict --output-dir work/predict_latest

# 从随机初始化训练；输出目录必须不存在
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py train --from-scratch --local --local-core-size 20 --data-bundle data --output-dir model/training_next

# 默认无几何直连，以下显式参数也可复现该设置
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py train --from-scratch --local --local-core-size 20 --data-bundle data --no-geometry-skip --output-dir work/geometry_skip_ablation_next

# 对照实验显式启用几何直连（110D分类器输入）
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py train --from-scratch --local --local-core-size 20 --data-bundle data --geometry-skip --output-dir work/with_geometry_skip_next

# 查看命令和参数
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py --help
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py view-predictions --help

# 运行回归测试
D:\Anaconda\envs\cad_graph_env\python.exe -B -m unittest discover -s python/tests -q
```

标注入口为 `labels-init`、`labels-apply`、`pick-face`、`select-host`；CAD 入口为 `cad`、`complete-windows`、`remove-surface-partitions`、`mesh`、`compare-geometry`；查看入口为 `view-predictions`、`view-cad`、`view-edges`。先使用 `<命令> --help` 查看选项。

CAD 第二阶段对蒙皮分割面只执行经同支撑面检查的合并，保留不满足条件的预测面；独立调用 `remove-surface-partitions --allow-partial` 可使用同样的部分处理策略。窗体构件的处理还需补回宿主蒙皮，避免留下窗口通孔。STEP 输出需通过面对应、受保护曲面的 5×5 参数采样、自由边、包围盒、实体数量及封闭体积检查，失败则保留第二阶段输入。几何保护不会改写分类器预测。

论文辅助脚本可按新位置直接执行，例如 `python/visualization/paper/render_test_gallery.py --help`。这些脚本会在显式渲染时写入论文图片目录。

Gmsh 表面网格命令为 `python/main.py mesh-gmsh`。使用 `--gmsh-module-dir` 指向独立 Gmsh 安装目录，`--controls` 指向从原模型固定下来的尺寸配置；原始和简化模型必须共用同一份配置。命令保存原生 `.msh`、三角形坐标 `.npz` 和逐次测量 `.json`，不覆盖已有结果。使用 `--inspect` 可只读取 STEP 包围盒和面数。

## 当前模型

唯一默认模型位于 `model/final_detection_model/`。当前数据为训练 75、测试 25，无验证集。正式训练为随机初始化、种子 123、固定 200 轮、四层局部 GNN、约 20 个核心面、共享三分类头；分类器仅接收64维GNN表示，默认不启用原始几何直连。归一化仅拟合训练集。预测直接使用 softmax argmax，无后处理。

数据和来源见 `data/manifest.json`，状态见 `data/records/training_status.json`；训练过程见 `model/final_detection_model/training_record/training_history.csv`，测试结果见 `model/final_detection_model/evaluation/`。095 参与过表示敏感性诊断，其个体成绩不作为独立泛化验证。`source_snapshot/` 是正式训练时的源码证据，按原样保留。
