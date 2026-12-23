"""GTCA-Net 模型与绘图尺寸，复用第一阶段训练的网络定义。

对应第一阶段的 c08_terminal_attention。保留原检查点的参数名与缓冲区名。
输入为带通后的肌电波形（μV），按 IM EMG4、IM EMG5 排列，采样率 2,000 Hz。
每个窗口含 400 个采样点（200 ms），输出为窗末右肘角速度（rad/s）。

绘图时，卷积部分用 [批量 B, 通道 C, 时间 T]，时序编码用 [B, T, C]。
    两路输入 [B, 2, 400] → 两个独立分支各 [B, 8, 100]
    → 沿通道拼接 [B, 16, 100] → 融合卷积 [B, 48, 100]
    → 平均池化 [B, 48, 20] → 转置 [B, 20, 48]
    → 线性投影 + 位置编码 [B, 20, 64]
    → 时序块 1 → 时序块 2 → 全窗加性注意力 [B, 64]
    → 回归头 → 物理尺度换算 [B, 1]

两个时序块的膨胀率分别为 1、2。块内先做核宽为 5 的逐通道卷积，
再做门控变换 V ⊙ GELU(G)，两次运算各自带预归一化和残差连接。
注意力以末位置为查询，将 20 个位置的得分归一化后加权汇总原编码。
"""

import math
from pathlib import Path

import torch

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ultra_speed_decoding.temporal_components import CANDIDATES, ComponentTemporalModel


class GTCANet(ComponentTemporalModel):
    """默认统计量用于尺寸检查，加载检查点时会恢复训练集统计量。"""

    def __init__(self, mean=(0.0, 0.0), scale=(1.0, 1.0), target_scale=math.radians(100)):
        super().__init__(mean, scale, target_scale, **CANDIDATES["c08_terminal_attention"])


def standalone_source():
    """从训练使用的类生成可独立运行的 PyTorch 源码，避免手动同步两份实现。"""
    from inspect import getsource
    from src.ultra_speed_decoding.raw_sat import WaveformFrontend
    from src.ultra_speed_decoding.temporal_components import ChannelTransform, TemporalBlock, TemporalReadout

    definitions = (WaveformFrontend, ChannelTransform, TemporalBlock, TemporalReadout,
                   ComponentTemporalModel, GTCANet, _example)
    options = {"c08_terminal_attention": CANDIDATES["c08_terminal_attention"]}
    return "\n\n".join([
        f'"""{__doc__}"""', "import math\nimport torch\nfrom torch import nn",
        f"CANDIDATES = {options!r}\n", *(getsource(obj) for obj in definitions),
        'if __name__ == "__main__":\n    _example()\n',
    ])


def _example():
    model = GTCANet().eval()
    # 使用已有混训检查点时，可在此加载其 state_dict。
    # model.load_state_dict(torch.load("equal.pt", map_location="cpu", weights_only=True))
    print(model)
    print(f"Trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    with torch.inference_mode():
        example = torch.zeros(1, 2, 400)
        print(f"{tuple(example.shape)} -> {tuple(model(example).shape)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="显示 GTCA-Net 结构，或导出完整的单文件模型定义。")
    parser.add_argument("--export", type=Path, help="保存为仅依赖 PyTorch 的新文件")
    args = parser.parse_args()
    if args.export:
        source = standalone_source()
        with args.export.open("x", encoding="utf-8") as output:
            output.write(source)
    else:
        _example()
