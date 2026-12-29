"""Publish a verified MSE comparison next to the existing GTCA ablation results."""
from pathlib import Path

from src.gtca_ablation_evaluation import read
from src.gtca_ablations import ROOT, SPEC as ORIGINAL, u
from src.gtca_mse_structure import BASE, GROUPS, SPEC
from src.gtca_mse_structure_stats import HEADING, build_section


APPENDIX = '## ULTra 第一阶段训练条件与测试速度矩阵'


def insert_section(original: bytes, section: str) -> bytes:
    """Only add the fresh section; preserve the appendix and unrelated edits verbatim."""
    newline = b'\r\n' if b'\r\n' in original else b'\n'
    payload = section.strip().encode('utf-8').replace(b'\n', newline)
    if not payload.startswith(HEADING.encode() + newline):
        raise ValueError('Unexpected report heading')
    if HEADING.encode() in original:
        if payload in original:
            return original
        raise ValueError('Report already contains different MSE ablation results')
    boundary = newline + APPENDIX.encode() + newline
    if original.count(boundary) != 1:
        raise ValueError('Cannot identify the appendix boundary')
    offset = original.index(boundary) + len(newline)
    return original[:offset] + payload + newline*2 + original[offset:]


def verified_results(run):
    audit = u.read_json(run/'evaluation.json')
    manifest = u.read_json(run/'manifest.json')
    if (audit['manifest'] != u.sha256(run/'manifest.json')
            or audit['outputs']['metrics.csv'] != u.sha256(run/'metrics.csv')
            or manifest['spec'] != SPEC or manifest['groups'] != list(GROUPS)
            or len(audit['checkpoints']) != 850 or len(audit['test_samples']) != 80
            or audit['test_samples'] != u.read_json(BASE/'evaluation.json')['test_samples']):
        raise ValueError('Missing or inconsistent MSE results')
    for name in ('manifest.json', 'metrics.csv', 'evaluation.json'):
        path = BASE/name
        if manifest['hashes'][path.relative_to(ROOT).as_posix()] != u.sha256(path):
            raise ValueError(f'Changed paired baseline: {name}')
    rows = read(run/'metrics.csv')
    text = build_section(rows, run)
    worst = max(audit['validation_max'].values())
    delta = max(audit['reuse_metric_max'].values())
    return text.rstrip() + (
        '\n\n**核查结果**　复用 170 个完整模型，新训 680 个结构变体。'
        '共复核 850 个模型、80 个受试者与速度组合及 2,000 条逐种子测试记录。'
        f'验证 MSE 最大复算绝对差为 {worst:.3g} (rad/s)²，'
        f'完整模型三项测试指标与原 A5 的最大绝对差为 {delta:.3g}。\n')


def publish(run: Path):
    section = verified_results(run)
    report = ROOT/ORIGINAL['report']
    before = report.read_bytes()
    after = insert_section(before, section)
    if after == before:
        print('Verified existing MSE results', report, flush=True)
        return
    if report.read_bytes() != before:
        raise ValueError('Report changed during publication')
    report.write_bytes(after)
    if report.read_bytes() != after:
        raise IOError('Failed to verify the published report')
    print('Inserted MSE results', report, flush=True)
