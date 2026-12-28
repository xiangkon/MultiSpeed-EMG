# MultiSpeed-EMG

使用 GTCA-Net 从双路表面肌电估计肘屈伸角速度。ULTra 三速和 BHaM 双速混训默认采用分组相对 RMSE 最大值与均值组合损失，训练上限 5,000 步，直接输出 rad/s。单训使用 MSE。参见[默认配置](configs/gtca_default.json)和[损失公式与实验结果](docs/report/ULTra与BHaM跨速度肌电解码_GTCA_5000步上限.md#默认混训损失函数)。

ULTra-MoCap 实验默认纳入 P02–P13 共 12 人，仅排除 P01。参见[文档导航与 GTCA-Net 实验协议](docs/README.md)和[第一阶段结果汇总](docs/report/ULTra-MoCap肘关节跨速度肌电解码报告.md)。

## 运行

Windows PowerShell，使用 Conda `pt`（Python 3.12.16）。依赖版本见 `requirements.txt`，神经网络训练需要匹配 CUDA 的 PyTorch。

```powershell
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_losses.py check_loss --check
conda run --no-capture-output -n pt python scripts/bham_gtca.py check_bham --check
```

上述命令使用已有训练周期参考误差和冻结批次，各检查一名受试者的一个种子，不保存正式模型。正式运行和历史对照见[实验协议](docs/README.md#gtca-net-实验协议)。肘角度批次可用 `python scripts/ultra_angle_decoder.py batch --dry-run` 在已激活的 `pt` 环境中预览。

## 数据可视化

在仓库根目录运行任一命令，打开对应数据集的桌面查看器。

```powershell
# ULTra-MoCap
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset ultra

# BHaM_2026（肘屈伸，肱二头肌与肱三头肌长头）
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset bham --subject B001 --speed 60

# Elbow-EMG-IMU（0.0kg）
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset elbow

# K2MUSE（双侧下肢平地步行）
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset k2muse

# Baetens-2026（平地步行，原始 GON 角速度与肌电）
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset baetens
```

试次选择、只读检查和截图导出见[数据可视化说明](docs/数据可视化与肌电预处理.md)。

## 数据与结果

- `datasets/ULTra-MoCap/` 保存原始数据、已确认的有效运动区间及处理记录。
- `outputs/ULTra-MoCap/` 保存冻结特征、正式结果与补充分析。目录不纳入 Git。
- `outputs/ULTra-MoCap/.migration/` 保存迁移清单及被重定位的原始清单。当前清单指向本仓库位置。原始数据与模型权重依据文件哈希校验。

## 文档

- [两库 GTCA-Net 最终报告（5,000 步上限）](docs/report/ULTra与BHaM跨速度肌电解码_GTCA_5000步上限.md)
- [历史探索实验汇总](docs/report/ULTra与BHaM跨速度肌电解码训练步数及损失函数比较.md) · [各数据集的解码报告](docs/README.md#各数据集的解码报告)

- [ULTra-MoCap 角速度、肘角度与瞬时低速实验方案](docs/ULTra-MoCap跨速度解码实验方案.md) · [BHaM 双速度方案](docs/BHaM双速度肌电解码实验方案.md)
- [两库 GTCA-Net 消融方案](docs/ULTra与BHaM跨速度肌电解码_GTCA_5000步消融实验方案.md)
- [多速度混合训练下肘关节角速度肌电解码的慢速精度保持](docs/汇报/多速度混合训练下肘关节角速度肌电解码的慢速精度保持.md)
- [低速角速度补充验证报告](docs/report/ULTra-MoCap肘关节跨速度肌电解码报告.md#瞬时低速补充验证)
