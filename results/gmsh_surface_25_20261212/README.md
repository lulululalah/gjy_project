# 25 个测试模型的单次 Gmsh 表面三角网格

已检查 25 个模型的原始、简化输入，共计划 50 份网格。已执行 50 项单次网格生成任务，成功保存并重开核对 44 份原生网格，其中 22 个模型前后均完成。失败及超时案例在下表单独标出。

每个模型的前后版本共用原模型生成的同一份尺寸场配置。论文、训练数据、模型权重及 STEP 文件均未修改；未执行第二或第三次测量。

|编号|模型|原始状态|简化状态|原始三角形数|简化三角形数|网格文件|
|---|---|---|---|---:|---:|---|
|014|C-300  Avion de Transporte|SUCCESS|SUCCESS|57358|57318|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/014/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/014/r1_simplified.msh>)|
|019|Convair F-102A|TIMEOUT|TIMEOUT|—|—||
|027|Dornier 228|SUCCESS|SUCCESS|82352|79196|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/027/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/027/r1_simplified.msh>)|
|028|Dornier Do 228|SUCCESS|SUCCESS|80496|78340|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/028/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/028/r1_simplified.msh>)|
|029|E195-E2|SUCCESS|SUCCESS|133298|125304|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/029/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/029/r1_simplified.msh>)|
|030|Embraer E175|SUCCESS|SUCCESS|80554|74210|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/030/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/030/r1_simplified.msh>)|
|031|Embraer EMB-710C Carioca|SUCCESS|SUCCESS|75604|75068|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/031/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/031/r1_simplified.msh>)|
|036|F/A-18 Hornet|SUCCESS|SUCCESS|194604|191650|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/036/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/036/r1_simplified.msh>)|
|039|Fokker 50|SUCCESS|SUCCESS|100428|97086|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/039/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/039/r1_simplified.msh>)|
|042|Honda HA-420 Hondajet|SUCCESS|SUCCESS|48626|48626|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/042/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/042/r1_simplified.msh>)|
|044|J20|SUCCESS|SUCCESS|114894|111456|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/044/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/044/r1_simplified.msh>)|
|046|Lockheed L-1011 baseline for 30mm edf|SUCCESS|SUCCESS|107332|99192|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/046/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/046/r1_simplified.msh>)|
|048|Mitsubishi_Zero|SUCCESS|SUCCESS|51551|51551|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/048/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/048/r1_simplified.msh>)|
|052|PW-5 Smyk|SUCCESS|SUCCESS|55796|55796|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/052/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/052/r1_simplified.msh>)|
|057|RV-12|SUCCESS|SUCCESS|72970|72970|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/057/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/057/r1_simplified.msh>)|
|059|S-3A Viking|SUCCESS|SUCCESS|74848|74830|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/059/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/059/r1_simplified.msh>)|
|064|Su-27 Flanker|SUCCESS|SUCCESS|131418|126674|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/064/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/064/r1_simplified.msh>)|
|069|Tu-22M3|SUCCESS|SUCCESS|210342|210074|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/069/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/069/r1_simplified.msh>)|
|075|Avion leger.step|SUCCESS|SUCCESS|129820|129026|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/075/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/075/r1_simplified.msh>)|
|076|109-ww1-standart-e-1-aircraft CATIA STP_standart-e1|SUCCESS|SUCCESS|399400|398314|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/076/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/076/r1_simplified.msh>)|
|079|1|TIMEOUT|TIMEOUT|—|—||
|082|245-A-10 fairchild republic stp igs_A-10|FAILED|FAILED|—|—||
|083|27- DC-10 SolidWorks stp igs_DC 10|SUCCESS|SUCCESS|135812|134790|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/083/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/083/r1_simplified.msh>)|
|094|AULIRA 2|SUCCESS|SUCCESS|36710|31094|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/094/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/094/r1_simplified.msh>)|
|095|Boeing 787 Dreamliner - M. Mushaf Khan|SUCCESS|SUCCESS|95023|83726|[原始](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/095/r1_original.msh>) / [简化](<D:/projects/gjy_byproject/results/gmsh_surface_25_20261212/meshes/095/r1_simplified.msh>)|

`.msh` 为 Gmsh 原生网格，`.npz` 保存实际三角形坐标与连接关系，JSON/log 保存参数和完整性检查。超时或失败项不作为已生成的完整网格。

尺寸控制沿用既定中档：最大尺寸 D/45；固定端部加密区尺寸为最大尺寸的 0.4；过渡宽度 0.08D；曲率控制 16；Delaunay 表面算法。D 仅由原始模型计算并在配对中复用。

## 未完成项

- 019 原始：TIMEOUT；阶段 MESHING；See worker log and last saved phase。
- 019 简化：TIMEOUT；阶段 MESHING；See worker log and last saved phase。
- 079 原始：TIMEOUT；阶段 MESHING；See worker log and last saved phase。
- 079 简化：TIMEOUT；阶段 MESHING；See worker log and last saved phase。
- 082 原始：FAILED；阶段 MESHING；The 1D mesh seems not to be forming a closed loop。
- 082 简化：FAILED；阶段 MESHING；The 1D mesh seems not to be forming a closed loop。

## 交互查看

从项目根目录运行下列命令，将编号替换为索引中的成功案例。`original` 为原始版，`simplified` 为简化版。查看命令只读取现有网格，不重新生成。

```powershell
D:\Anaconda\envs\cad_graph_env\python.exe work/gmsh_surface_25_20261212/open_mesh.py 014 original
```
