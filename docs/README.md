# MultiSpeed-EMG 研究文档

**[GTCA-Net 两库最终报告](report/ULTra与BHaM跨速度肌电解码_GTCA_5000步上限.md)** 汇总 5,000 步上限下的损失公式、单训与混训、基线对照、消融实验及统计检验。

[实验方案与数据处理](#实验方案与数据处理) · [各数据集的解码报告](#各数据集的解码报告) · [默认训练协议](#gtca-net-实验协议) · [本地复核](#本地复核) · [历史归档](#本地历史归档)

## 实验方案与数据处理

| 文档 | 内容 |
|---|---|
| [两库 GTCA-Net 消融方案](ULTra与BHaM跨速度肌电解码_GTCA_5000步消融实验方案.md) | Full 与 A1–A5 的分组、输入标准化、损失、配对控制及验收 |
| [ULTra-MoCap 跨速度解码实验方案](ULTra-MoCap跨速度解码实验方案.md) | 角速度与肘角度的 H1、H2，时域特征基线及瞬时低速补充验证 |
| [BHaM 双速度肌电解码实验方案](BHaM双速度肌电解码实验方案.md) | 第一阶段四模型对照、纳入范围、完整周期划分和统计判据 |
| [数据可视化与肌电预处理](数据可视化与肌电预处理.md) | 五个数据集的查看器、时间轴及 ULTra 肌电处理与运动区间 |

## 各数据集的解码报告

| 数据集 | 评价范围 | 报告内容 |
|---|---|---|
| [ULTra-MoCap](report/ULTra-MoCap肘关节跨速度肌电解码报告.md) | 第一阶段 12 人，右肘屈伸，Slow、Normal、Fast | 四模型训练与测试矩阵、基线配对检验及早期瞬时低速补充验证 |
| [BHaM](report/BHaM双速度肌电解码报告.md) | 22 人，肘关节 60°/s 和 120°/s | 四模型单训与混训对照、逐人变化及完整测试矩阵 |
| [Baetens-2026](report/Baetens-2026右膝双路跨速度肌电解码报告.md) | 14 人，平地行走右膝，按整次重复留出 | 双路解码结果、实验方案与有效周期统计 |
| [Elbow-EMG-IMU](report/Elbow-EMG-IMU_0kg_跨速度肌电解码报告.md) | 6 人，0 kg 候选主动屈曲核心段 | 三种基线、GTCA-Net 三速误差平衡、H1 与 H2 探索性评估及数据审查 |
| [K2MUSE](report/K2MUSE右膝跨速度肌电解码报告.md) | 19 人，平地行走右膝，Trial01 三速配对 | 五路与双路解码对照、试次质检、步速与角速度求导对照 |

跨数据集的历史对照见[探索实验汇总](report/ULTra与BHaM跨速度肌电解码训练步数及损失函数比较.md)，包括网络结构、消融、损失筛选和训练步数。论文与组会材料见[慢速精度保持研究](汇报/多速度混合训练下肘关节角速度肌电解码的慢速精度保持.md)。

## GTCA-Net 实验协议

ULTra 和 BHaM 共用[默认配置](../configs/gtca_default.json)，每名受试者独立建模。BHaM 纳入 22 人，按 60°/s 和 120°/s 两档训练，通道及抽样见[两库消融方案](ULTra与BHaM跨速度肌电解码_GTCA_5000步消融实验方案.md)。下表列出 ULTra 的三速设置。

ULTra-MoCap 右肘屈伸默认纳入 P02–P13 共 12 人，仅排除 P01。每人每档各 1 条记录，共 36 条。按 `datasets/ULTra-MoCap/dataset_config.json` 读取确认的运动区间。先按时间顺序将完整周期分给训练、验证和测试集（约 60%、20%、20%），再在各段内滤波和分窗。Slow、Normal、Fast 测试段分别有 3,493、4,118、4,017 个窗口。

| 环节 | 当前设置 |
|---|---|
| 输入 | 肱二头肌和肱三头肌两路原始肌电（IM EMG4、IM EMG5），2 kHz，四阶 20–450 Hz 零相位带通。每窗 200 ms，每通道 400 点，步长 20 ms。标准化只拟合训练池。 |
| 标签 | 在各划分内对 100 Hz 的肘关节逆运动学角度用 21 帧、三阶 Savitzky–Golay 滤波器求导，预测窗末有符号角速度（rad/s）。 |
| 模型 | [c08_terminal_attention](../src/ultra_speed_decoding/temporal_components.py)，62,341 个参数。分流卷积和融合卷积生成 20 个时间位置，两个时序块提取局部特征，窗末查询注意力汇总全窗。推理只输入双路肌电。 |
| 训练 | 单训用 MSE。混训以训练周期内两折交叉预测的同档 RMSE 为参照，取批内各档相对 RMSE 的最大值与算术均值的平均。直接输出 rad/s。Adam 学习率 0.000148，批大小 64，梯度范数上限 1。每次 5,000 步，每 50 步按各训练档等权验证 MSE 选步。 |
| 评价 | 同一测试速度固定留出窗口。先在每人内平均种子 0–4，再对 12 人等权平均。主表报告组均值之比，配对分析使用逐人差值。10% 是组均值增幅的工程参考线。 |

### 本地复核

从仓库根目录使用 Conda `pt` 和 CUDA。以下检查沿用本地冻结特征、训练周期参考误差、历史检查点和训练批次索引，每库用首位受试者和种子 0 检查 5,000 步选步流程，不生成正式结果。

```powershell
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_losses.py check_loss --check
conda run --no-capture-output -n pt python scripts/bham_gtca.py check_bham --check
```

正式运行时去掉 `--check`，将运行标识换成新的目录名。两库的默认入口分别训练 60、110 个混训模型，在 `outputs/gtca_default/<数据集>/<运行标识>/` 保存清单、权重和评估结果。默认消融使用[两库消融入口](../scripts/gtca_ablations.py)及[消融配置](../configs/gtca_ablations.json)。[MSE 对照入口](../scripts/gtca_mse_comparison.py)复核历史同速单训及混训结果。

## 历史实验与复核

早期架构筛选采用尺度归一化 MSE，见[十种候选架构的验证排名](../outputs/ULTra-MoCap/speed_decoding/experiments/temporal_components_ten/components_ten_v1_20261219/validation_ranking.csv)。[瞬时低速验证结果](report/ULTra-MoCap肘关节跨速度肌电解码报告.md#瞬时低速补充验证)沿用早期冻结的五模型测试集。

ULTra 的 `--all-losses` 等专用选项沿用原对照设计。原始单库消融入口 `ultra_speed_gtca_ablations.py` 和 BHaM 第一阶段矩阵入口 `bham_speed.py` 保留对应历史协议。

损失比较另补训 P05 的 5 个尺度归一化混训对照。读出比较另补训 P05 的 20 个固定权重读出对照。其余归档对照按相同受试者和测试窗口汇总。具体依赖见[损失配置](../configs/ultra_speed_decoding/gtca_loss_comparison.json)和[原消融配置](../configs/ultra_speed_decoding/gtca_ablations.json)。`datasets/` 和 `outputs/` 由 Git 忽略，归档结果链接需在具备本地数据和运行目录的环境中打开。

[ULTra 候选 4 的五组消融](report/ULTra与BHaM跨速度肌电解码训练步数及损失函数比较.md#候选-4-的五组消融)中，A1 移除局部时间卷积分支，A2 移除门控通道分支，A3 移除两个编码块，A4 仅取窗末特征，A5 改用全批次 MSE 混训。12 月 22 日的[早期四组配置](../configs/ultra_speed_decoding/gtca_report_12.json)沿用当时的编号。

## 本地历史归档

旧报告保存在项目同级的 `假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/`。查阅原实验时，保留项目与备份的相对位置。

- [五模型角速度与角度研究报告](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra跨速度肌电解码研究报告.md)保存原始 H1、H2 结果和逐人附录。
- [扩展实验与早期波形对照](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra跨速度肌电解码研究报告（简化版）.md)保存旧版候选的完整矩阵。
- [MLP 逐人预测检查](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/ULTra十一受试者角速度预测检查_prediction_review_20261211_221702.md)与[前两批文件移动记录](../../假肢控制项目备份/MultiSpeed-EMG_20261221/docs/report/项目精简移动清单_20261221.md)供历史核查。
