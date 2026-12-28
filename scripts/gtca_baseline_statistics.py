"""Print the three paired 5k analyses as Markdown, without changing the archives."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gtca_baseline_statistics import BHAM, BALANCE, GROUPS, SPEEDS, results


NAMES = {'ultra':'ULTra', 'bham':'BHaM', 'slow':'慢速', 'normal':'常速', 'fast':'快速',
         'overall':'整体', 'cnn_lstm':'CNN-LSTM', 'cnn':'CNN', 'mlp':'MLP',
         'Full':'Full', 'A5':'A5', 'max':'最大增幅', 'mean':'平均增幅', 'range':'档间极差',
         'rmse':'RMSE', 'nrmse':'NRMSE', 'r2':'R²'}


def table(headers, lines):
    def join(row):
        if len(row) != len(headers):
            raise ValueError(row)
        return '| ' + ' | '.join(row) + ' |'
    return '\n'.join([join(headers), join(['---']*len(headers)), *map(join, lines)])


def prob(value):
    return f'{value:.5f}' if value >= 0.00001 else f'{value:.3g}'


def interval(triple, digits, suffix=''):
    point, low, high = triple
    return f'{point:.{digits}f}{suffix} [{low:.{digits}f}, {high:.{digits}f}]'


def details(title, text):
    return f'<details>\n<summary>{title}</summary>\n\n{text}\n\n</details>'


def comparisons(rows, family, metric='rmse', controls=None):
    headers = {
        'structure':['速度','基线','A5','基线值','优势 [95% CI]','A5 更优'],
        'within':['速度','基线','同速单训','混训','变化 [95% CI]','混训升高'],
        'slow':['对照档','基线','慢速减对照档 [95% CI]','慢速增幅更大'],
        'balance':['指标','对照','对照减 Full [95% CI]','Full 更低'],
    }
    lines = []
    for r in rows:
        m = r['model']
        if r['family'] != family or r['metric'] != metric or (controls and m not in controls):
            continue
        pct = family == 'within' and metric != 'r2'
        digits = 2 if pct or family in ('balance', 'slow') else 5
        effect = interval([r['difference'], r['lo'], r['hi']], digits, '%' if pct else '')
        p = prob(r['holm'])
        if r['holm'] < .05:
            p = f'**{p}**'
        line = [NAMES[r['dataset']], NAMES[r['endpoint']], NAMES[m]]
        if family in ('structure','within'):
            line.extend([f"{r['reference']:.5f}", f"{r['other']:.5f}"])
        line.extend([effect, f"{r['positive']}/{r['n']}", prob(r['p']), p])
        lines.append(line)
    return table(['数据集', *headers[family], '原始 p', 'Holm p'], lines)


def sections(run):
    tests, individual, means = results(run)
    for f in ('structure','within'):
        yield comparisons(tests, f)
        for m in ('nrmse','r2'):
            if f == 'structure':
                caption = f"{NAMES[m]} 配对结果"
            else:
                caption = 'NRMSE 相对增幅' if m=='nrmse' else 'R² 绝对变化（混训减单训）'
            yield details(caption, comparisons(tests, f, m))
        if f == 'within':
            yield comparisons(tests, 'slow')
    yield table(['数据集','模型','最大增幅（%）','平均增幅（%）','档间极差（百分点）','慢速增幅最高'],
                [[NAMES[r['dataset']], NAMES[r['model']], *[interval(r[k],2) for k in BALANCE],
                  f"{r['slow_max']}/{r['n']}"] for r in means])
    yield comparisons(tests,'balance',controls=['A5'])
    yield table(['数据集','模型','慢速','常速','快速','最大增幅','极差（百分点）'],
                [[NAMES[r['dataset']], NAMES[r['model']],
                  *[f"{r['group_pct'][k]:.2f}%" if k in r['group_pct'] else '—'
                    for k in SPEEDS['ultra']],
                  f"{r['group_max']:.2f}%", f"{r['group_range']:.2f}"] for r in means])
    yield details('Full 与三种基线的逐人配对差（百分点）',
                  comparisons(tests, 'balance', controls=GROUPS[2:]))
    for ds, speeds in SPEEDS.items():
        lines = [[r['subject'], NAMES[r['model']], *[f'{r[k]:.2f}' for k in (*speeds,*BALANCE)]]
                 for r in sorted((r for r in individual if r['dataset']==ds),
                                 key=lambda r:(r['subject'],GROUPS.index(r['model'])))]
        head = ['受试者','模型', *[NAMES[k]+'（%）' for k in speeds],
                '最大（%）','平均（%）','极差（百分点）']
        yield details(NAMES[ds]+' 逐人增幅及档间极差', table(head, lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bham-run', type=Path, default=BHAM/'bham_direct_baselines_5k_v1_20261228')
    args = parser.parse_args()
    print('\n\n'.join(sections(args.bham_run.resolve())))
