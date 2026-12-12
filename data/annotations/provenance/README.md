# 来源与模型复核

先使用上一级的 [model_index.csv](../model_index.csv) 按当前模型编号定位资料。

| 路径 | 内容 |
|---|---|
| `catalog/manifest.json` | 75 个补充模型的来源、作者、许可和整机筛选信息 |
| `catalog/criteria.json` | 整机筛选范围 |
| `catalog/not_admitted.json` | 未接纳候选的筛选结论 |
| `catalog/summary.json`、`catalog/verification.json` | 来源筛选汇总和核验 |
| `model_reviews/manifest.json` | 75 个模型的复核汇总，含完整结果记录 |
| `model_reviews/designs/001.json` 等 | 按当前编号存放的形态设计 |
| `model_reviews/tail_markings/` | 按当前编号存放的尾翼标识设计 |
| `model_reviews/morphology_plans.json` | 形态范围与方案汇总 |
| `model_reviews/tail_numbering_plan.json` | 尾翼编号的名称依据和范围 |
| `model_reviews/编号对照表.json` | 历史编号与当前补充模型编号的对应 |
| `index.json` | 全部保留来源及历史复核记录的现位置和内容哈希 |

重复的逐模型结果已由 `model_reviews/manifest.json` 完整承接。已删除图册的页面、渲染和截图元数据已清理。

旧标签审查位于 `../../records/label_history/`，标识调研位于 `../../records/research/`，替补来源位于 `../replacements/sources/`。索引中的 `retained` 相对于 `data/`，`original` 保留原位置。历史记录内的旧运行路径属于原始记录内容；当前文件位置请使用索引及 `data/manifest.json`。
