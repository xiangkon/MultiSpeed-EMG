# 源码导航

画 GTCA-Net 结构图时，先看 [gtca_net.py](ultra_speed_decoding/gtca_net.py) 顶部的各层尺寸。这里的 `GTCANet` 与[第一阶段训练](../scripts/ultra_speed_gtca_losses.py) 共用 `c08_terminal_attention` 的实现。

在仓库根目录的 PowerShell 中运行第一条命令可查看结构和参数量。需要复制完整模型定义时，第二条命令会把训练使用的类、前向传播和运行示例写入独立文件，仅依赖 PyTorch。目标文件已存在时会停止，避免覆盖。

```powershell
conda run -n pt python -m src.ultra_speed_decoding.gtca_net
conda run -n pt python -m src.ultra_speed_decoding.gtca_net --export "$env:TEMP\GTCA_Net.py"
```

## GTCA-Net 与速度解码

| 要查看的内容 | 实现 |
|---|---|
| 肌电预处理与运动区间 | [肌电](preprocessing/ultra_emg.py) · [区间](preprocessing/ultra_motion_ranges.py) |
| 整周期划分、分窗、角速度标签 | [data.py](ultra_speed_decoding/data.py) |
| 输入波形与双肌肉卷积 | [波形重建](ultra_speed_decoding/raw_ablation.py) · [WaveformFrontend](ultra_speed_decoding/raw_sat.py) |
| 门控时序块与全窗注意力 | [temporal_components.py](ultra_speed_decoding/temporal_components.py) |
| 训练、损失、验证选权 | [训练循环](ultra_speed_decoding/raw_sat_study.py) · [损失函数](ultra_speed_decoding/gtca_losses.py) · [训练配置](../configs/ultra_speed_decoding/gtca_loss_comparison.json) |
| 性能矩阵与配对检验 | [矩阵](ultra_speed_decoding/extended_evaluation.py) · [统计](ultra_speed_decoding/gtca_ablation_evaluation.py) |
| 消融对照 | [运行入口](../scripts/ultra_speed_gtca_ablations.py) · [联合卷积、时间卷积、门控与读出方式](ultra_speed_decoding/gtca_ablation_models.py) |
| 基线模型 | [共享训练流程、Ridge、CNN-LSTM](ultra_speed_decoding/additional_models.py) · [OLS 与三种 CNN 结构](ultra_speed_decoding/control_models.py) |

## 保留范围与探索归档

[ultra_speed_decoding](ultra_speed_decoding/) 保留基线、GTCA-Net、两者共用的数据与评价代码，以及低速分析。波形 CNN 和 CNN-LSTM 由[波形基线入口](../scripts/ultra_speed_raw_sat.py)的 `--waveform-model` 参数选择。`RawSAT` 还用于跨数据集对照，`c07_gated_convolution` 用于读出消融，`c08_terminal_attention` 是 GTCA-Net。

探索阶段的源码、配套脚本、配置和权重按仓库相对路径归档到 `E:\假肢控制项目备份\MultiSpeed-EMG_20261221\ultra_speed_exploration_20261222`。范围包括标签对照、特征和窗口筛选、专家模型、第二至第五阶段探索、RawSAT 变体及早期时序候选。主项目保留结果表和运行清单，GTCA 及波形基线仍会核对 `raw_sat_matrix` 的批次记录。

复查探索实验时，将备份中的目录按相对路径合并到独立的项目副本中。备份含部分共享模块修改前的完整版本，恢复时用它们替换副本中的对应文件。更早迁移的运行产物仍在上一级备份目录。新运行记录当前源码的真实哈希，读取已完成实验时核对[已验证的版本](ultra_speed_decoding/__init__.py)。

## 其他目录

| 目录 | 用途 |
|---|---|
| [preprocessing](preprocessing/) | 原始记录读取、滤波、归一化与时间对齐 |
| [motion_decoding](motion_decoding/) | 共享肌电特征和神经网络 |
| [ultra_angle_decoding](ultra_angle_decoding/) | ULTra 肘角度解码 |
| [elbow_cross_dataset](elbow_cross_dataset/) | Elbow-EMG-IMU 的[数据划分](elbow_cross_dataset/data.py)、[训练](elbow_cross_dataset/training.py)、[评价](elbow_cross_dataset/evaluation.py)与[第一阶段对照](elbow_cross_dataset/first_stage.py) |
| [visualization](visualization/) | 数据浏览、运动显示与绘图 |

命令行入口位于 [scripts](../scripts/)，实验参数位于 [configs](../configs/)，方法和结果见 [docs](../docs/README.md)。
