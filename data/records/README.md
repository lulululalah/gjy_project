# 状态与维护记录

| 路径 | 内容 |
|---|---|
| `training_status.json` | 当前正式模型、训练完成状态、测试指标及结果位置 |
| `verification.json` | 数据绑定、集合隔离及最近一次整理校验 |
| `maintenance/` | 清理、训练接纳和目录整理记录 |
| `label_history/` | 原有模型的历史标签审查及待审查线索 |
| `research/` | 外观标识等背景调研 |

状态与核验文件中的模型、标注和维护文件引用相对于本目录；`run_directory` 明确按项目根目录定位。正式数据以 `../manifest.json` 为准，正式模型位于 `../../model/final_detection_model/`。

维护记录保留当时运行路径和哈希，用于说明历史操作。此次目录迁移的原位置和现位置映射见 `maintenance/organization_20261211.json`。
