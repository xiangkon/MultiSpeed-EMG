# ULTra 跨速度肘角度解码假设验证

OLS、Ridge、MLP、CNN-Deep、CNN-LSTM 沿用[角速度实验](ULTra跨速度肌电解码假设验证.md)的默认名单（P02–P13 共 12 人，含 P05）、种子 0–4、四个基础与三个等样本量混合条件。五个模型使用同一周期划分、肌电通道和预测时刻。OLS、Ridge 与 MLP 使用 200 ms 整窗六维特征。CNN-Deep 和 CNN-LSTM 使用同窗的 20 个子窗，输入形状为 3 特征 × 2 通道 × 20 时间步。模型预测窗末的右肘屈曲角度，直接采用经过来源哈希核对、与冻结标签时刻对齐的 IK 角度（rad）。角度沿用 IK 零位。三个神经网络以固定的 100° 对应弧度值缩放训练损失，沿用各自的 5,000 步预算及验证选权规则。OLS 与 Ridge 沿用原闭式解与训练速度权重，Ridge 按验证集选惩罚。

H1 主比较为完整混合训练减 Slow 单独训练在同一 Slow 测试段上的角度 RMSE。H2 使用完整混合模型和三条测试段，按真实瞬时角速度绝对值及已冻结的训练阈值分层，比较低速减高速的角度 NRMSE 和相对误差一阶差分 RMS。两项均以对应区间的真实角度 RMS 为分母，解释取决于 IK 角度零位。评价同时保存绝对误差、绝对差分、各试次分层样本量及有效差分对数。三项主比较沿用逐模型 Holm 校正和受试者配对统计，种子先在受试者内平均。

实现位于 `src/ultra_angle_decoding/`，入口为 `scripts/ultra_angle_decoder.py`。批次配置为 `configs/ultra_angle_decoding/study.json`，五种模型配置位于同目录下的 `models/`。当前全批次共 420 个任务（12 人 × 7 种条件 × 5 个模型），合计 2,100 次拟合。原 11 人批次保留 385 个任务、1,925 次拟合的归档范围。五种模型共享默认 6 个训练进程名额，同一任务的五个种子顺序执行。OLS 与 Ridge 用 CPU，三个神经网络训练和预测用 CUDA。存在唯一匹配的角速度特征缓存时直接复用，也可用 `--dataset-manifest` 指定。角度目标在加载相应划分时按冻结时刻读取。

单组运行位于 `outputs/ULTra-MoCap/angle_decoding/experiments/training_speed/<条件>/<模型>/angle_rad_<受试者>_<时间>/`。批次索引位于实验目录的 `study_angle_rad_<时间>/manifest.json`。训练后可检查各组选择历史，再单独执行评价。批次完整性和模型文件校验通过后读取测试窗口。评价为每组补充测试预测、指标、汇总、曲线与报告，批次报告和 CSV 给出五个模型的 H1/H2 配对结果、受试者差值和性能矩阵。

```powershell
conda run --no-capture-output -n pt python scripts/ultra_angle_decoder.py batch --dry-run
conda run --no-capture-output -n pt python scripts/ultra_angle_decoder.py batch
conda run --no-capture-output -n pt python scripts/ultra_angle_decoder.py batch --resume-study $study_manifest
conda run --no-capture-output -n pt python scripts/ultra_angle_decoder.py evaluate --study-manifest $study_manifest
```

`batch --models` 可先执行指定模型，再用同一个批次索引继续其余任务。续跑跳过已校验的完整任务。
