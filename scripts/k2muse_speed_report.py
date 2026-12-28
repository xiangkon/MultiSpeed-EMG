"""Publish one protected, run-specific Markdown report as complete seeds become available."""
import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.k2muse_speed_decoding.evaluation import MODELS, NAMES, _read, _results, write_report
from src.k2muse_speed_decoding.inputs import TWO, PARAMETERS
from src.k2muse_speed_decoding.overview import overview, plot_input_comparison
from src.k2muse_speed_decoding.paired_inputs import compare_inputs
from src.k2muse_speed_decoding.verification import verify
from src.preprocessing.emg import sha256


def methods(run, cfg, count):
    def link(label, path):
        path = Path(os.path.relpath(path, ROOT/'docs/report')).as_posix().replace(' ', '%20')
        return f'[{label}]({path})'

    architectures = ['| 模型 | ULTra 参数量 | 本轮参数量 | 本轮结构 |',
                     '|---|---:|---:|---|']
    for model, label, old in zip(MODELS, NAMES, (62341, 117537, 62817, 2561)):
        architectures.append(f'| {label} | {old:,} | {cfg["parameters"][model]:,} | {cfg["descriptions"][model]} |')
    paths = ' · '.join([link('训练清单',run/'manifest.json'), link('逐种子测试指标',run/'metrics.csv'),
                        link('检查点与逐窗预测',run/'fits'), link('质检及时间划分', ROOT/cfg['splits']),
                        link('训练入口', ROOT/'scripts/k2muse_speed_train.py'),
                        link('评估入口', ROOT/'scripts/k2muse_speed_report.py'),
                        link('ULTra 第一阶段报告', ROOT/'docs/report/ULTra-MoCap肘关节跨速度肌电解码报告.md')])
    return '\n\n'.join([
        '## 评价范围与方法',
        '按[Trial01 质检方案](K2MUSE右膝跨速度肌电解码报告.md#trial01-质检与跨速度训练评估方案)采用 19 人的 57 条平地行走记录。'
        'P01 快速试次出现肌电相位漂移，未纳入三速配对。P11 裁去运动学异常段后纳入，文末另作敏感性分析。'
        '局部幅值标记保留。三档为 0.5、1.0、1.5 m/s。只使用五路模型，未开展消融或双路实验。',
        '输入为右腿 CH5–CH9（RF、VL、VM、BF、ST，μV）。每人每档按时间顺序划分完整右步态周期。'
        '训练、验证、测试各 1,002、346、319 个周期，对应 55,313、18,138、16,481 个窗口。'
        '三档测试窗分别为 5,637、5,536、5,308 个。分区内独立进行四阶 Butterworth 20–450 Hz 双向带通，'
        '在 2,000 Hz 时钟取标签时刻前 200 ms 的 400 点，步长 20 ms，避开两端各 200 ms。'
        '右膝屈曲角在 100 Hz 下用 21 点三阶 Savitzky–Golay 直接求导，舍弃两端各 10 帧，屈膝为正。'
        '结果衡量同一受试者同一次行走中后续时段的离线解码，跨试次、跨人及实时性能仍需另测。',
        '\n'.join(architectures),
        '每人独立训练，标准化参数只来自所用训练池。混训对各速度等权估计标准化参数，'
        '批量 64，有放回抽样，每批三档样本数按 21、21、22 轮换。四个模型共享相同条件与种子下的批次。'
        '单训及三个基线混训用归一化残差 MSE。GTCA-Net 混训沿用 ULTra 候选 4，'
        '按慢、常、快分组计算 RMSE，以 (11、14、11)/36 加权后除以 q，q = 100π/180 rad/s，无平滑项。'
        '各模型均用 Adam，波形网络学习率 0.000148、梯度范数上限 1，MLP 学习率 0.001。'
        '每 50 步验证一次，单训按对应速度 MSE 最低点选步，混训按三档等权验证 MSE 最低点选步。'
        '同速比较中，单训与混训更新总数相同，混训每档获得的抽样次数约为单训的三分之一。',
        f'本轮在 Conda pt、{cfg["gpu"]} 上训练。已复核纳入汇总的 {count:,} 份检查点、'
        '批次索引摘要、训练池标准化参数、验证选步、三档逐窗预测与测试指标。',
        paths])


def publish(run, cfg, seed_count, checked, directory, last):
    # The run identifier is unique. Only this invocation's own interim files can be refreshed.
    tag = run.name.removeprefix(cfg['method_version']+'_')
    out = ROOT/'docs/report'/f'K2MUSE右膝跨速度肌电解码结果_{tag}.md'
    figure = out.parent/'figures'/f'k2muse_speed_decoding_{tag}.png'
    figure.parent.mkdir(parents=True, exist_ok=True)
    _, seeds, _, _, means = _read(run)
    if len(seeds) != seed_count or checked != 304*seed_count:
        raise RuntimeError('Recheck newly completed seeds before reporting')
    if not last and (out.exists() or figure.exists()):
        raise FileExistsError(f'Protected report already exists: {out}')
    tmp = directory/out.name
    tmp_fig = directory/figure.name
    text = overview(means, len(seeds), tmp_fig)
    intro = '\n\n'.join([f'![四种模型的慢速误差、三档相对变化与混训精度](figures/{figure.name})',
                         text, methods(run, cfg, checked)])
    write_report(run, tmp, intro)
    if _read(run)[1] != seeds:
        raise RuntimeError('Seed count changed during report creation')
    for file, digest in last.items():
        if sha256(file) != digest:
            raise RuntimeError(f'Interim report was edited: {file}')
    for source, dest in ((tmp_fig, figure), (tmp, out)):
        contents = source.read_bytes()
        with dest.open('wb' if dest in last else 'xb') as file:
            file.write(contents)
    print('REPORT', out, flush=True)
    return out, figure


def append_control(run, cfg, five_run, checked, tmp):
    """Add the completed control to the original study report. Preserve its existing results."""
    five_cfg = json.loads((five_run/'manifest.json').read_text(encoding='utf-8'))
    if (tuple(cfg['channels']) != TWO or cfg['parameters'] != PARAMETERS or checked != 1520
            or any(c['status'] != 'complete' for c in (cfg, five_cfg))):
        raise ValueError('Expected completed, verified RF/BF control and five-muscle reference')
    for item in ('conditions', 'models', 'seeds', 'updates', 'batch_size', 'validation_interval',
                 'target_scale_rad_s', 'waveform_lr', 'waveform_gradient_clip', 'mlp_lr',
                 'gtca_mixed_weights', 'optimizer', 'selection', 'dataset'):
        if cfg[item] != five_cfg[item]:
            raise ValueError(f'Different training protocol: {item}')
    for filename in ('channels.csv', 'trials.csv', 'dataset_config.json'):
        key = f"{cfg['dataset']}/{filename}"
        if cfg['sha256'][key] != five_cfg['sha256'][key]:
            raise ValueError(f'Changed dataset reference: {filename}')
    five_tag = five_run.name.removeprefix(five_cfg['method_version']+'_')
    tag = run.name.removeprefix(cfg['method_version']+'_')
    report = ROOT/'docs/report'/f'K2MUSE右膝跨速度肌电解码结果_{five_tag}.md'
    original = report.read_text(encoding='utf-8')
    title = '## 双路原版对照实验'
    if title in original or five_run.name+'/manifest.json' not in original:
        raise ValueError(f'Unrelated report or control already exists: {report}')
    figure = report.parent/'figures'/f'k2muse_rf_bf_{tag}.png'
    people, seeds, _, _, means = _read(run)
    headlines, tables = _results(people, means)
    text = overview(means, len(seeds), tmp/figure.name, '    /    RF + BF')
    network = ['| 模型 | 参数量 | 原版结构 |','|---|---:|---|']
    for model,label in zip(MODELS,NAMES):
        network.append(f'| {label} | {cfg["parameters"][model]:,} | {cfg["descriptions"][model]} |')
    link = Path(os.path.relpath(run, report.parent)).as_posix()
    sections = [title, f'{cfg["completed"][:10]} 完成。按质检方案固定使用右腿股直肌 RF（CH5）与'
                '股二头肌 BF（CH8），所有人及速度共用这对屈伸肌。沿用 ULTra 第一阶段的四种原版网络，'
                '在 K2MUSE 上从头训练。与五路实验使用相同 19 人、相同时间边界、训练与验证规则。'
                '双路独立完成 1,520 次训练，得到 4,560 组测试结果，所有检查点均已复核。',
                *headlines, '\n'.join(network),
                f'[双路运行清单]({link}/manifest.json) · [双路逐种子指标]({link}/metrics.csv) · '
                f'[双路检查点与预测]({link}/fits) · [训练入口](../../scripts/k2muse_speed_train.py)（`--two-channel`）',
                f'![双路 RF 与 BF 的解码精度及混训增幅](figures/{figure.name})',
                text, *tables]
    control = title+'\n\n'+re.sub(r'(?m)^##', '###', '\n\n'.join(sections[1:]))
    comparison = compare_inputs(five_run, run)
    pair_fig = figure.with_name(f'k2muse_input_comparison_{tag}.png')
    plot_input_comparison(five_run, run, tmp/pair_fig.name)
    comparison = comparison.replace('### 三速混训 RMSE（rad/s）',
        f'![五路扩容与双路原版的配对差异](figures/{pair_fig.name})\n\n### 三速混训 RMSE（rad/s）')
    if original != report.read_text(encoding='utf-8'):
        raise RuntimeError('Study report changed while generating the comparison')
    if figure.exists() or pair_fig.exists():
        raise FileExistsError('Protected comparison figure already exists')
    for dest in (figure, pair_fig):
        with dest.open('xb') as stream:
            stream.write((tmp/dest.name).read_bytes())
    with report.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'+control+'\n\n'+comparison+'\n')
    print('REPORT', report, flush=True)


def main(run, follow, five_run=None):
    run = run.resolve()
    checked = 0
    processed = []
    last = {}
    while True:
        cfg = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if (tuple(cfg['channels']) == TWO) != (five_run is not None):
            raise ValueError('Supply --five-run only when appending the RF/BF control')
        seeds = _read(run)[1]
        if len(seeds)==5 and cfg['status'] != 'complete':
            sleep(2)
            continue
        new = [seed for seed in seeds if seed not in processed]
        if new:
            checked += verify(run, cfg, new, ROOT)
            processed.extend(new)
            if _read(run)[1] != seeds:
                continue
            with TemporaryDirectory() as temp:
                if five_run is not None:
                    if len(seeds) == 5:
                        append_control(run, cfg, five_run.resolve(), checked, Path(temp))
                    elif not follow:
                        raise RuntimeError('All five seeds are required for the control comparison')
                else:
                    files = publish(run, cfg, len(seeds), checked, Path(temp), last)
                    last = {p:sha256(p) for p in files}
        if len(seeds) == 5 or not follow:
            if not seeds:
                raise RuntimeError('No complete seed for paired evaluation yet')
            return
        sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--follow', action='store_true', help='Refresh on each complete paired seed')
    parser.add_argument('--five-run', type=Path, help='Reference five-muscle run for the RF/BF comparison')
    args = parser.parse_args()
    main(args.run, args.follow, args.five_run)
