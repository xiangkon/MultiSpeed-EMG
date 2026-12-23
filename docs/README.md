# MultiSpeed-EMG 研究文档

**当前任务是用每位受试者的一个模型，连续估计慢速、常速和快速肘屈伸的角速度。** 默认方案为 GTCA-Net，三速混训使用分组平滑 RMSE。当前范围见[第一阶段 12 人结果](report/ULTra跨速度肌电解码第一阶段结果汇总（纳入P05，12人）.md)，[原 11 人结果](report/ULTra跨速度肌电解码第一阶段结果汇总.md)保留用于历史对照。

| 要查的问题 | 文档 |
|---|---|
| 单训和混训相差多少？基线与四组消融的统计结果如何？ | [性能矩阵、配对检验与消融](report/ULTra跨速度肌电解码第一阶段结果汇总（纳入P05，12人）.md) |
| 怎样组织论文和组会汇报？ | [论文式汇报](汇报/ULTra跨速度肌电解码论文式汇报.md) |
| 为什么选择窗末查询架构？ | [十种候选架构的直接比较](report/SS-RawSAT十种直接训练架构比较_components_ten_v1_20261219.md)。该轮混训使用尺度归一化 MSE。 |
| 为什么改用分组平滑 RMSE？ | [六种混训损失、逐人结果和置信区间](report/GTCA-Net三速损失函数比较_20261221.md) |
| 怎样核对肌电、运动学与试次时间轴？ | [数据可视化](数据可视化.md) · [肌电预处理与运动区间](肌电信号预处理.md) |

## GTCA-Net 实验协议

ULTra-MoCap 右肘屈伸默认纳入 P02–P13 共 12 人，含 P05，仅排除 P01。每人每档各 1 条记录，共 36 条。按 `datasets/ULTra-MoCap/dataset_config.json` 读取确认的运动区间。每名受试者独立训练。先按时间顺序将完整周期分给训练、验证和测试集（约 60%、20%、20%），再在各段内滤波和分窗。Slow、Normal、Fast 测试段分别有 3,493、4,118、4,017 个窗口。

| 环节 | 当前设置 |
|---|---|
| 输入 | 肱二头肌和肱三头肌两路原始肌电（IM EMG4、IM EMG5），2 kHz，四阶 20–450 Hz 零相位带通。每窗 200 ms，每通道 400 点，步长 20 ms。标准化只拟合训练池。 |
| 标签 | 在各划分内对 100 Hz 的肘关节逆运动学角度用 21 帧、三阶 Savitzky–Golay 滤波器求导，预测窗末有符号角速度（rad/s）。 |
| 模型 | [c08_terminal_attention](../src/ultra_speed_decoding/temporal_components.py)，62,341 个参数。分流卷积和融合卷积生成 20 个时间位置，两个时序块提取局部特征，窗末查询注意力汇总全窗。推理只输入双路肌电。 |
| 训练 | 三种单训用普通 MSE。混训按 Slow、Normal、Fast 分别计算平滑 RMSE，权重为 0.30、0.42、0.28，平滑尺度 0.15 rad/s。Adam 学习率 0.000148，批大小 64，梯度范数上限 1。每次 5,000 步，每 50 步按训练速度等权的验证 MSE 选权。 |
| 评价 | 同一测试速度固定留出窗口。先在每人内平均种子 0–4，再对 12 人等权平均。主表报告组均值之比，配对分析使用逐人差值。10% 是组均值增幅的工程参考线。 |

### 本地复核

从仓库根目录使用 Conda `pt` 和 CUDA。以下检查沿用本地冻结特征、历史检查点和训练批次索引，在临时目录短程训练，不生成正式结果。

```powershell
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_losses.py check_loss --check
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_ablations.py check_ablation --check
```

正式运行时去掉 `--check`，将运行标识换成新的目录名。损失入口默认训练当前方案，`--all-losses` 比较六种损失。消融入口补训 A2、A3、A4。两个 GTCA 入口和 `ultra_speed_raw_sat.py` 默认读取[12 人波形实验配置](../configs/ultra_speed_decoding/waveform_cohort.json)，逐一核对原 11 人与 P05 的数据划分。仅复现旧范围时加 `--legacy-11`。

损失比较另补训 P05 的 5 个尺度归一化混训对照。读出比较另补训 P05 的 20 个固定权重读出对照。其余归档对照按相同受试者和测试窗口汇总。具体依赖见[损失配置](../configs/ultra_speed_decoding/gtca_loss_comparison.json)和[原消融配置](../configs/ultra_speed_decoding/gtca_ablations.json)。`datasets/` 和 `outputs/` 由 Git 忽略，归档结果链接需在具备本地数据和运行目录的环境中打开。

后续训练、统计和报告默认只用 12 人。报告按[四组消融配置](../configs/ultra_speed_decoding/gtca_report_12.json)编号，A1 为联合替换双路编码和局部时间卷积，A2 为移除门控通道分支，A3 为仅取末端特征，A4 为普通 MSE 混训。历史入口和归档目录保留当时的编号。

## 补充研究

- **试次速度与瞬时速度**　Slow 表示整条慢速试次，瞬时低速也出现在其他试次的停顿和换向附近。早期研究分别以 H1 和 H2 检验这两个问题。参见[角速度假设与划分细节](ULTra跨速度肌电解码假设验证.md)、[肘角度协议](ULTra跨速度肘角度解码假设验证.md)、[低速补充验证设计](ULTra低速角速度解码补充验证指导.md)和[低速验证结果](report/ULTra低速角速度解码补充验证报告.md)。
- **Elbow-EMG-IMU**　0 kg 试次只评价候选主动屈曲段。参见[数据审查](report/Elbow-EMG-IMU_0kg_节点1数据可用性审查_20261214_200449.md)和[早期 H1、H2 探索性评估](report/Elbow-EMG-IMU_0kg_探索性评估_20261214_225538_083792.md)。第一阶段汇总另列波形基线结果，尚未在该数据集评价 GTCA-Net。

## 本地历史归档

旧报告保存在项目同级的 `假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/`。查阅原实验时，保留项目与备份的相对位置。

- [五模型角速度与角度研究报告](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra跨速度肌电解码研究报告.md)保存原始 H1、H2 结果和逐人附录。
- [扩展实验与早期波形对照](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra跨速度肌电解码研究报告（简化版）.md)保存旧版候选的完整矩阵。
- [MLP 逐人预测检查](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra十一受试者角速度预测检查_prediction_review_20261211_221702.md)与[前两批文件移动记录](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/项目精简移动清单_20261221.md)供历史核查。
