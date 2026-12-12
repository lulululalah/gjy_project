# 数据目录

当前数据版本：`all_shared_edges_b787_095_20261210`。共 100 个飞机模型，训练 75、测试 25，无验证集。模型编号、名称、来源、标签和文件路径以 `manifest.json`、`index.csv` 为准。

| 集合 | 来源补充模型（含替补） | 原有模型 | 合计 | 面数 |
|---|---:|---:|---:|---:|
| 训练 | 57 | 18 | 75 | 53,439 |
| 测试 | 20 | 5 | 25 | 26,420 |

## 按用途查找

| 路径 | 用途 | 数量 |
|---|---|---:|
| `manifest.json` | 正式数据清单、来源、哈希及集合绑定 | 100 个模型 |
| `index.csv` | 当前编号、名称与集合对照 | 100 行模型记录 |
| `plane_model/after_two/` | 用于识别的完整整机 STEP | 100 份 |
| `plane_model/source/` | 来源 CAD | 100 份 |
| `plane_model/label/` | 与整机逐面编号绑定的标签 | 100 份 |
| `plane_model/native/` | 可用 OpenVSP 源文件 | 71 份 |
| `features/` | 逐模型特征 CSV | 100 份 |
| `splits/` | 训练、测试汇总 CSV 和整机分配记录 | 3 份 |
| `annotations/` | 按模型查询的标注、来源、替补及划分依据 | `model_index.csv` 含 100 个模型 |
| `records/` | 当前状态、核验、维护、历史标签审查与调研 | 见目录说明 |

模型文件说明见 [plane_model/README.md](plane_model/README.md)，标注与来源说明见 [annotations/README.md](annotations/README.md)，状态与维护说明见 [records/README.md](records/README.md)。

`plane_model/after_two/` 是现有识别流程的正式模型入口。`source/` 保存来源几何；OpenVSP 文件只在已有源文件的情况下保留。`features/` 和 `splits/` 内容相互绑定，请通过整机数据流程维护。

## 类别与数据约束

类别统一为背景 `0`、铆钉 `1`、小特征 `2`（`surface_feature`）。窗区与贴花同属小特征；`window` 和 `decal` 为兼容语义别名。整体座舱罩、机身蒙皮及整块舱门保持背景。

划分按整机、来源及几何分组，训练与测试没有交叉。归一化只用训练集拟合。095 已替换 C295；095 参与过表示敏感性诊断，其个体成绩不作为独立泛化验证。

## 校验与训练状态

在项目根目录运行：

```powershell
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py verify-data
D:\Anaconda\envs\cad_graph_env\python.exe -B python/main.py predict --verify-only
```

当前状态见 `records/training_status.json`，数据核验见 `records/verification.json`。正式模型和测试成绩位于 `../model/final_detection_model/`。

本次整理只调整记录的位置、分类和相关引用；正式数据清单、索引、CAD、标签、特征、集合 CSV 及模型权重保持原样。旧记录位置映射和清理结果见 `records/maintenance/organization_20261211.json`。
