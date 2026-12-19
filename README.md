# 飞机CAD面级特征识别

当前数据为100个完整飞机模型：训练75个、测试25个，不设置验证集。模型、标签、来源与划分以 `data/manifest.json`、`data/index.csv` 为准。

当前训练状态：**75/25从零训练已完成，默认模型已切换为无几何直连**。采用四层局部GNN、约20个核心面、一共享三分类头、随机种子123、固定200轮。来源采样权重为1；归一化只使用训练集，测试集仅在最后评价一次。预测直接使用softmax argmax，无后处理。

旧权重、旧训练结果、候选模型、中间重复文件与临时备份已清理。当前100份来源CAD、识别CAD、逐面标签、特征CSV和可用OpenVSP文件保留；来源与标注核验记录位于 `data/annotations/provenance/`。清理记录见 `data/records/maintenance/cleanup_20261210.json`。

| 集合 | 模型数 | 面数 |
|---|---:|---:|
| 训练 | 75 | 53,439 |
| 测试 | 25 | 26,420 |

类别为背景0、铆钉1、小特征2（`surface_feature`）。窗区和贴花统一为小特征，整体座舱罩、机身蒙皮和整块舱门属于背景。其余99个模型的标签和几何保持不变；095为新替换模型。

## 目录

- `data/`：当前100模型、来源、标签、特征、划分与核验记录。
- `model/final_detection_model/`：本轮唯一默认模型、归一化、训练记录和测试结果。
- `python/`、`src/`、`include/`：识别、CAD处理源码和测试。
- `build/Release/`、`3rdParty/`：特征导出程序与编译运行依赖。
- `model/final_detection_model/training_record/`：当前模型训练配置、逐轮记录与验收记录。
- [论文 PDF](paper/manuscript/main.pdf) 和 [LaTeX 源稿](paper/manuscript/main.tex) 位于 `paper/manuscript/`。
- [当前实验索引](results/current_model/README.md) 汇总 [25 架飞机的单次识别结果](results/single_pass_batch_20261219/per_model.csv) 和 [22 组配对的串行网格计时](results/single_pass_serial_20261219/timing_by_aircraft.csv)。
- `work/` 包含复现所需的扩展测试变体、Gmsh 运行环境和恢复记录。旧实验的网格参数仍由串行复算脚本读取。

## 常用命令

```powershell
# 核对100份数据及训练/测试隔离
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py verify-data

# 本轮模型完成后核对默认模型及保存的测试结果
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py predict --verify-only

# 从零训练，输出目录必须不存在
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py train --from-scratch --local --local-core-size 20 --data-bundle data --output-dir model/training_next
```

训练状态见 `data/records/training_status.json`，数据说明见 [data/README.md](data/README.md)，命令说明见 [python/README.md](python/README.md)。

论文表 4 将 25 架原始测试飞机与 121 个变体的 7,230 个铆钉面合并统计，铆钉精确率为 0.9958，召回率为 0.8899，F1 为 0.9399，IoU 为 0.8866。背景和小特征仅在 25 架原始飞机上评价。原始测试集的小特征 F1 为 86.19%，三分类准确率为 99.19%。095 参与过表示敏感性诊断，其个体成绩不作为独立泛化验证。
