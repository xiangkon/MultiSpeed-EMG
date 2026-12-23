# MultiSpeed-EMG

基于 ULTra-MoCap 双路表面肌电，使用 GTCA-Net 估计三档速度下的右肘屈伸角速度。仓库同时保留肘角度解码、瞬时低速分析和第二数据集评价。

ULTra-MoCap 实验默认纳入 P02–P13 共 12 人，仅排除 P01。参见[文档导航与 GTCA-Net 实验协议](docs/README.md)和[第一阶段 12 人结果](docs/report/ULTra跨速度肌电解码第一阶段结果汇总（纳入P05，12人）.md)。

## 运行

Windows PowerShell，使用 Conda `pt`（Python 3.12.16）。依赖版本见 `requirements.txt`，神经网络训练需要匹配 CUDA 的 PyTorch。

```powershell
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_losses.py check_loss --check
conda run --no-capture-output -n pt python scripts/ultra_speed_gtca_ablations.py check_ablation --check
```

上述命令依赖本地数据、冻结特征和历史模型，使用临时目录检查短程训练。肘角度批次可用 `python scripts/ultra_angle_decoder.py batch --dry-run` 在已激活的 `pt` 环境中预览。

## 数据可视化

在仓库根目录运行任一命令，打开对应数据集的桌面查看器。

```powershell
# ULTra-MoCap
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset ultra

# Elbow-EMG-IMU（0.0kg）
conda run --no-capture-output -n pt python scripts/visualize/visualize_ultra.py --dataset elbow
```

试次选择、只读检查和截图导出见[数据可视化说明](docs/数据可视化.md)。

## 数据与结果

- `datasets/ULTra-MoCap/` 保存原始数据、已确认的有效运动区间及处理记录。
- `outputs/ULTra-MoCap/` 保存冻结特征、正式结果与补充分析。目录不纳入 Git。
- `outputs/ULTra-MoCap/.migration/` 保存迁移清单及被重定位的原始清单。当前清单指向本仓库位置。原始数据与模型权重依据文件哈希校验。

## 文档

- [跨速度角速度解码协议](docs/ULTra跨速度肌电解码假设验证.md)
- [跨速度肘角度解码协议](docs/ULTra跨速度肘角度解码假设验证.md)
- [论文式汇报提纲](docs/report/ULTra跨速度肌电解码论文式汇报提纲.md)
- [低速角速度补充验证报告](docs/report/ULTra低速角速度解码补充验证报告.md)
