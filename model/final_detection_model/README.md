# 当前正式模型：无几何直连

模型通过46维节点输入和6维边输入进行四层局部图学习，分类器只接收最终64维GNN表示。
训练75、测试25，种子123，固定200轮，291,143个参数；预测直接使用softmax argmax。

权重和归一化：`model.pth`、`stats.npz`；输入绑定：`manifest.json`。
训练记录：`training_record/`；测试结果：`evaluation/`；选用及复核：`acceptance/`。
训练输入快照：`input_record/`；训练时源码：`source_snapshot/`，按原样保留。

该架构由用户在单种子对照后选用；测试集此前参与过诊断和开发，结果属于开发集上的固定划分评价。
初始权重位于training_record，原训练完成记录中的权重文件名按原运行根目录记录。
