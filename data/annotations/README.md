# 标注资料：先按模型查找

本目录保存标注依据、来源信息及修订记录。真正用于训练的逐面标签位于 `../plane_model/label/`，当前类别和绑定关系以 `../manifest.json` 为准。

**查找某个飞机：先打开 [model_index.csv](model_index.csv)。** 这张表按当前 001–100 编号列出名称、集合、来源、标注记录、形态设计和标签位置。空白表示该模型没有对应类型的补充记录。

## 目录用途

| 目录 | 内容 | 查找方式 |
|---|---|---|
| `rivets/` | 75 个补充模型的铆钉记录 | 当前编号，如 `001.json` |
| `label_reviews/` | 当前标签范围的复核结论 | 079 修订、座舱罩背景范围 |
| `provenance/catalog/` | 来源、作者、许可及整机筛选信息 | 索引表中的 `source_catalog` |
| `provenance/model_reviews/` | 模型复核汇总、形态设计和尾翼标识 | 索引表中的 `model_review`、`shape_design`、`tail_marking` |
| `replacements/` | 078、095 的接纳记录与来源资料 | 主记录 `078.json`、`095.json`；来源在 `sources/` |
| `feature_revisions/` | 当前特征表示版本依据 | `boundary_invariant_20261210.json` |
| `splits/` | 当前训练、测试集合的修订依据 | 集合变更记录 |

## 索引字段

`model_index.csv` 中的文件路径均相对于 `data/`。路径后的 `#/...` 是 JSON 内的条目位置，数组下标从 0 开始；模型编号仍以 `dataset_id` 为准。

- `annotation_record`：清单绑定的模型标注记录。
- `label_scope_record`：共享类别规则或该模型的复核结论。
- `source_catalog`、`model_review`：来源与模型复核条目。
- `shape_design`、`tail_marking`：按当前编号排列的形态设计和尾翼标识记录。
- `labels`：实际逐面标签 JSON。

`provenance/index.json` 保留资料原位置、现位置和哈希，用于核对。旧标签审查和待审查线索集中在 `../records/label_history/`，标识调研在 `../records/research/`。旧记录中的历史路径和编号保留原样，现行结果以正式清单和标签为准。
