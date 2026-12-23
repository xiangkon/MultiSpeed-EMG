# ULTra 角速度解码原始协议与时域特征基线

本篇记录 H1、H2 的初始设计和时域特征基线。[GTCA-Net 当前实验](README.md#gtca-net-实验协议)沿用相同的整周期划分和测试时刻，GTCA-Net 与两个 CNN 基线直接输入双路肌电波形。[肘角度实验](ULTra跨速度肘角度解码假设验证.md)沿用本篇的两个假设。

## 目标与范围

H1 比较同一低速测试集上的低速单独训练与混合训练 MLP，主要指标为混合减单速度的 RMSE。H2 复用混合模型，比较真实瞬时低速与高速区间的 NRMSE 和相对误差一阶差分 RMS。结论适用于同一试次内分段泛化的离线 MLP，不涉及跨会话或在线控制精度。

新实验默认纳入 P02–P13 共 12 人，按数据集配置的 `excluded_subjects` 仅排除 P01。每人独立建模，Slow、Normal、Fast 各一条，共 36 条试次。每个模型有四个基础条件和三个等样本量混合条件，使用配对种子 0–4，共 84 组任务、420 次拟合。

原 11 人批次排除 P01 和 P05，每个模型有 77 组任务、385 次拟合。历史结果保留原范围。新批次的模型比较使用同一份 12 人数据清单和对应的 MLP 参照批次。

## 数据、时间与划分

先读取 `datasets/ULTra-MoCap/dataset_config.json` 中已确认的 `effective_motion`，严格采用保存的首尾包含帧范围及 EMG 半开时间区间；不重新检测、不修改原文件。保留配置内的 0.5 s 上下文、中间停顿与换向。核验来源哈希、Raw Marker 帧、IK 时间、EMG 帧/子帧与共同记录时钟；100 Hz IK 与 2000 Hz EMG 不按行号对齐。

完整周期定义为平滑肘角度的相邻两个显著谷值之间。周期定位使用 100 Hz 角度、21 帧三阶 Savitzky–Golay 平滑，谷值显著性至少 10°、间距至少 0.5 s，仅用于确定划分。丢弃有效范围两端不完整周期。完整周期按时间顺序尽量 60%/20%/20% 分配，先向下取整，再按小数余数从大到小分配剩余周期，同分按训练、验证、测试顺序；验证和测试均至少一个周期。不足 5 个完整周期时停止，需调整实验方案，不随机拆散窗口。所有训练条件共用同一逐人逐速度划分。

划分完成后，各段分别进行四阶 Butterworth 20–450 Hz 带通、`sosfiltfilt` 零相位滤波。原始 V 仅换算一次为 μV，不进行整流或 3 Hz 包络低通。段两端各舍弃 200 ms 滤波边缘，窗口也完全位于各自段内。原始肘角度以 ° 读取，仅在各段标签计算前乘 π/180 转为 rad，再独立用 21 帧三阶 Savitzky–Golay 导数得到 rad/s，舍弃半窗边缘。周期划分的 10° 显著性继续使用原始角度单位。此为离线处理；窗口本身使用过去肌电，零相位预处理不代表在线因果实现。

采用过去 200 ms（400 点）窗口、20 ms 步长，预测窗口右端时刻的肘角速度。标签时刻落在 100 Hz IK 网格，特征顺序为 RMS(二头/三头)、MAV(二头/三头)、WL(二头/三头)，共 6 维；WL 为相邻采样绝对差之和。复用现有特征实现。输入通道固定为 IM EMG4/IM EMG5。

本轮输入从原始肌电生成；既有包络与全数据 P95 文件保留，不参与训练标准化，也不重算。输入均值/方差仅使用相应条件的训练样本；混合条件按速度等权计算。目标采用预先固定的 1.7453292519943295 rad/s 比例缩放（原 100°/s 的等价换算），不拟合测试统计量；模型直接输出 rad/s，训练归一化损失的物理尺度保持一致。

当前数据版本为 `ultra_speed_features_v2_rad_s`，训练版本为 `ultra_speed_mlp_v2_rad_s`。预测、RMSE、误差标准差及误差一阶差分 RMS 统一为 rad/s，MSE 为 (rad/s)²；NRMSE、相对波动等比值无量纲。配置、数据清单、模型与运行索引均显式记录单位，读取旧 °/s 缓存或模型时拒绝混用。旧缓存保留，新版本在独立指纹目录生成；单位转换不改写原始数据、有效区间或已有缓存，也不续训旧单位批次。

## 训练与对照

MLP 为 6→64→32→1，ReLU 隐层、线性输出。Adam 学习率 1e-3，批大小 64，固定 5000 次更新，每 50 次记录验证 MSE；不提前停止，选择验证 MSE 最低的权重，同分选择较早步。混合条件验证损失对三速度等权，单速度条件仅使用自身验证段。所有条件预算相同。

混合条件每批按三速度尽量等量采样，余数轮换分配。等样本量条件以对应单速度训练窗口数为总量，从三速度训练段分别选择一个连续窗口块（数量相差不超过 1），抽取种子固定并保存索引；先抽块，再以相同更新预算训练。若某速度无足够窗口则停止，不能静默重复样本来扩充抽取池。模型抽批允许有放回采样。输入标准化仅拟合抽取池。

主预算是统一的初始训练预算，历史中保留收敛诊断。测试评价前检查全部条件的训练/验证曲线；如需追加预算，应作为新实验配置统一处理，不能按测试表现选择。

## 实现、配置、入口与产物

- 数据：`src/ultra_speed_decoding/data.py`；训练：`training.py`；统一评估：`evaluation.py`；命令编排：`cli.py`。
- 入口：`scripts/ultra_speed_decoder.py`，包含 `check`、`prepare`、`train`、`evaluate` 子命令，均提供 `--help`。
- 数据配置：`configs/ultra_speed_decoding/dataset.json`；实验范围：`study.json`；七个完整训练配置位于 `experiments/training_speed/<条件>/mlp.json`。
- 可复用数据：`outputs/ULTra-MoCap/speed_decoding/datasets/<方法版本>/<指纹>/`。指纹包括数据配置、数据集配置、原始来源哈希及数据实现哈希；分割后的 train/validation/test 分别保存 NPZ，单位与范围写入 `manifest.json`。已存在且完整、哈希一致的数据集可以复用，不覆盖。
- 训练：`outputs/ULTra-MoCap/speed_decoding/experiments/training_speed/<条件>/mlp/velocity_rad_s_<受试者>_<北京时间>/`，每个运行包含五个种子的模型、标准化、抽样索引、选择历史、复现配置、清单与报告。训练仅加载训练/验证 NPZ，不计算测试指标。
- 跨运行索引与后续统一评价保存在同一实验范围的 `study_rad_s_<北京时间>/`。索引只引用模型运行，不复制模型。临时启动器可删除，不是持久入口的依赖。
- 统一评价在全部 84 个运行、420 个种子结果及配置/数据/代码一致性检查通过后才加载测试 NPZ；缺失或失败时停止。每个运行补充稳定名称的测试预测、测试指标、指标汇总和 PNG；study 目录保存跨运行汇总、统计与来源索引，中文统一报告归入 `docs/report/`，报告 PNG 位于 `docs/report/figures/ultra_speed_<study目录名>/`。代表曲线使用种子 0，汇总使用所有种子。

默认路径相对于项目根目录；命令行显式相对路径相对于当前目录。数据检查只输出终端，不写数据或训练产物。所有新运行使用 Asia/Shanghai 到秒时间，重名追加三位编号。

原批次最多并行 6 个受试者与训练条件组合，组内五个种子顺序训练，单模型默认使用一个 CPU 计算线程。当前角速度入口的 `train` 每次处理一名受试者和一个条件。统一评价需另行提供完整批次索引。

## 统一评价定义

报告四基础条件与三速度的性能矩阵，以及三个等样本量条件的对应比较。按训练混合池的实际速度分布确定瞬时速度区间：近静止阈值为 `max(0.08726646259971647 rad/s, 3×标签速度噪声标准差估计)`，下限等价于原 5°/s。噪声估计取训练弧度角平滑残差的 MAD，按平滑残差增益修正，再乘 SG 导数系数的二范数；这是高频残差近似独立测量噪声的估计，单独记录估计值及方法。其余训练样本的 |ω| 三分位数作为低/中/高边界。在制作数据集时固定并保存，同一受试者所有条件共用，不能从测试分布调整。另报告未平滑残差导数 RMS，超过生效近静止阈值时标记供检查。

RMSE、NRMSE=RMSE/RMS(ω)、误差总体标准差、J_e=RMS(e_t−e_{t−1})、J_e/RMS(ω)分别报告。差分只使用相同试次、相同区间内且间隔恰为 20 ms 的相邻预测对；区间间不拼接差分。近静止相对指标不报告，零分母或有效对不足用空值。保留试次速度标签并列出各瞬时区间的来源构成。

五种子指标先在受试者内平均。H1 使用混合减低速单独的低速 RMSE；H2 使用低减高区间的 NRMSE、相对 J_e。预先选用双侧 Wilcoxon 符号秩检验，三个核心检验使用 Holm 校正，方向与效应量另报；全零差值 p=1。置信区间为固定随机种子的受试者配对差均值 bootstrap 95% CI。次要中高速和等样本量比较单独成族。统计不把窗口或模型种子当独立受试者。H2 同时检查绝对误差、噪声及区间来源。

## 正式命令与检查

```powershell
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py check
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py prepare
# 将 $dataset_manifest 设为 prepare 输出的 manifest.json 路径
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py train --config configs/ultra_speed_decoding/experiments/training_speed/slow/mlp.json --subject P02 --dataset-manifest $dataset_manifest
# 完成全部训练后，将 $study_manifest 设为完整批次索引路径
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py evaluate --study-manifest $study_manifest
```

`check --subjects P02` 可缩小只读检查范围。正式训练命令按完整配置执行；试跑预算/种子覆盖必须使用 `--pilot`，归入独立 cli_overrides 输出，不进入正式 study 评价。

## 三特征 Ridge 与 CNN-LSTM 扩展

沿用同批 MLP 的受试者名单、周期划分、200 ms 输入跨度、20 ms 输出步长、rad/s 标签与七种训练条件。三个模型使用相同的逐人、逐速度训练验证测试目标时刻。新增配置在 `configs/ultra_speed_decoding/experiments/training_speed/<条件>/{ridge,cnn_lstm}.json`，批次配置为 `study_ridge.json`、`study_cnn_lstm.json`。Quesada 的六特征配置仍对应原实验。

- **Ridge** 直接使用与 MLP 相同的整窗 RMS、MAV、WL 六维输入。复用 `src/motion_decoding/models.py` 的标准化、等组权重、无惩罚截距和闭式解。每个速度组的训练权重总和相同，三速度验证 MSE 等权。搜索 Quesada 配置中的九个 λ，选验证 MSE 最低者，同分时保留较小 λ。无梯度更新预算。五个种子索引保持与 MLP 配对，完整池的闭式解是确定性的，种子主要用于三个等样本量对照的片段抽样。
- **CNN-LSTM** 以同一 200 ms 窗细分为 20 个连续的 10 ms 小窗，每个小窗从独立划分带通后的信号提取双通道 RMS、MAV、WL，输入形状为 3 特征 × 2 通道 × 20 时间步。验证窗的首尾与 MLP 完全对齐，计算时用整窗特征与缓存核对。采用现有双层 CNN、三层 LSTM 和线性输出，保留源网络尺寸、dropout 0.2、Adam 学习率 0.000148 与梯度裁剪 1。每个条件、种子使用 5,000 次更新，批大小 64，每 50 步按对应验证 MSE 选择。混合条件使用尽量等量且余数轮换的三速度有放回抽样。

等样本量条件复用 MLP 的连续块抽取与种子设置。CNN-LSTM 在已抽取训练池上按速度等权拟合每通道、每特征的缩放。每个模型有 84 组训练任务，每组保存五个种子的权重或系数、训练/验证选择记录和实际训练索引。输出目录在 `outputs/ULTra-MoCap/speed_decoding/experiments/training_speed/<条件>/<模型>/`，批次索引为同实验范围内的 `study_<模型>_rad_s_<时间>/manifest.json`。训练实现为 `src/ultra_speed_decoding/additional_models.py`。评估实现为 `extended_evaluation.py`，复用 MLP 的误差和配对统计定义，核对两个批次的冻结数据清单、逐种子训练窗口索引和测试速度分层计数。各模型独立执行相同的 Holm 校正。每组用一张图汇集已见训练段的示例、三种测试速度预测和残差。三种模型结果见[原五模型研究报告（本地归档）](README.md#本地历史归档)。

```powershell
# $dataset_manifest 指向同一受试者范围的 MLP 批次索引中的 dataset_manifest
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py train --config configs/ultra_speed_decoding/experiments/training_speed/slow/ridge.json --subject P02 --dataset-manifest $dataset_manifest
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py train --config configs/ultra_speed_decoding/experiments/training_speed/slow/cnn_lstm.json --subject P02 --dataset-manifest $dataset_manifest
# 两个批次分别评估。$model_study 为本次 Ridge 或 CNN-LSTM 批次，$mlp_study 为已评估的 MLP 批次
conda run --no-capture-output -n pt python scripts/ultra_speed_decoder.py evaluate --study-manifest $model_study --mlp-reference $mlp_study
```

## 无正则线性回归与普通 CNN 对照

新增 `ols` 和 `cnn` 各七个训练条件，沿用同批 MLP 的受试者名单、五个种子、训练池索引、测试标签及速度阈值。完整配置在 `configs/ultra_speed_decoding/experiments/training_speed/<条件>/{ols,cnn}.json`，批次配置为 `study_ols.json` 和 `study_cnn.json`。

**无正则线性回归（`ols`）** 使用与 Ridge 相同的整窗 RMS、MAV、WL 六维输入、训练池标准化和截距。固定 λ=0，每个速度组的权重总和仍为 1/组数，组内窗口等权。混合条件因此求解加权最小二乘，单速条件等价于普通最小二乘。对加权中心化设计矩阵做最小二乘求解，秩不足时保存最小范数解，并记录矩阵秩和奇异值。验证集用于记录误差。完整训练池的五个种子给出相同系数，等样本量条件的种子用于复用配对片段。

**普通 CNN（`cnn`）** 使用与 CNN-LSTM 一致的 3 特征 × 2 通道 × 20 时间步输入。两个卷积块均为 32 个 1×12 卷积核、等长时间填充、ReLU 和时间维 2 倍最大池化。随后将 32×2×5 展平，经 32 单元全连接层、ReLU 和 dropout 0.2 输出一个角速度值（rad/s）。对照比较相同的卷积前端下，展平回归头和 LSTM 回归头的整体差异。保留 CNN-LSTM 的 Adam 学习率 0.000148、批大小 64、梯度裁剪 1、5,000 次更新和每 50 步的验证选择规则。

实现位于 `src/ultra_speed_decoding/control_models.py`，通过统一训练入口调用。两个模型分别保存到 `outputs/ULTra-MoCap/speed_decoding/experiments/training_speed/<条件>/<模型>/`，批次索引在同实验目录下以 `study_<模型>_rad_s_<时间>` 命名。正式训练由用户启动。批次全部完成后，统一评价入口可使用该批次索引与同一受试者范围的 MLP 批次索引执行 H1、H2，口径与前述模型一致。

## CNN-Deep

CNN-Deep（`cnn_deep`）与普通 CNN 使用相同的 `3 特征 × 2 肌电通道 × 20 时间步` 输入。每个 200 ms 窗包含 20 个 10 ms 子窗，以 20 ms 步长预测窗末肘角速度（rad/s）。RMS、MAV、WL 的提取、划分内滤波和训练池标准化沿用 CNN。

三层 Conv2D 仅沿时间轴卷积，输出通道为 16、32、64，卷积核宽为 5、3、3，时间维 padding 为 2、1、1。每层接 BatchNorm2d 和 ReLU，第二层的 ReLU 后接时间维 2 倍最大池化。第三层输出 `64 × 2 × 10`，展平为 1,280 维，经 32 单元全连接层、ReLU、dropout 0.1 和单值线性输出完成回归。

配置位于 `configs/ultra_speed_decoding/experiments/training_speed/<条件>/cnn_deep.json`，批次配置为 `configs/ultra_speed_decoding/study_cnn_deep.json`。实现位于 `src/ultra_speed_decoding/control_models.py`，入口为 `scripts/ultra_speed_decoder.py`。沿用 CNN 的 12 人、七个训练条件、五个配对种子、5,000 次更新和验证选权规则。输出位于 `outputs/ULTra-MoCap/speed_decoding/experiments/training_speed/<条件>/cnn_deep/`，批次索引为 `study_cnn_deep_rad_s_<时间>`。测试评价使用 `evaluate` 和 `--mlp-reference`。

## CNN-Expand

CNN-Expand（`cnn_expand`）沿用普通 CNN 的三特征、两通道和 20 个时间步。第一个卷积块输出 32 个特征图并将时间步池化到 10 后，新增一层 64 个 1×12 卷积核和 ReLU，采用等长填充，输出为 64×2×10。第二个卷积块用 32 个 1×12 卷积核将特征图降回 32，再沿时间轴池化到 5 步。展平得到 320 维，之后沿用 32 单元回归头、ReLU、dropout 0.2 和单一线性输出。模型共 60,737 个可训练参数。相对普通 CNN，该对照同时增加了卷积深度和参数量，两者的影响需结合解释。

沿用普通 CNN 的冻结数据、七种训练条件、12 人、种子 0–4、5000 次 Adam 更新、批大小 64、学习率 0.000148、梯度裁剪 1 及验证选权规则。配置为 `configs/ultra_speed_decoding/experiments/training_speed/<条件>/cnn_expand.json`，批次配置为 `configs/ultra_speed_decoding/study_cnn_expand.json`。复用 `control_models.py` 的训练和预测实现，输出到 `outputs/ULTra-MoCap/speed_decoding/experiments/training_speed/<条件>/cnn_expand/`，独立批次索引为 `study_cnn_expand_rad_s_<时间>/manifest.json`。正式训练由用户启动。训练与统一评价均使用 `scripts/ultra_speed_decoder.py`，评估仍以已评价的 MLP 批次校验测试划分和等样本量训练池。普通 CNN 和 OLS 的历史模型继续按原配置读回。
