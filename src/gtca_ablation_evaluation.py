"""Freeze selection before test inference and append verified ablation tables."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from src.gtca_ablations import (SPEC, ROOT, GROUPS, MSE, u, context, pool, paired_inputs,
                                   protocol, network, validate, location, load, selected, array_hash)
from src.gtca_shared_evaluation import predict, scores, write_csv
from src.bham_speed_decoding.analysis import signed_rank, holm
from src.gtca_default import DEFAULT_LOSS, archived_loss

METRICS = ('rmse','nrmse','r2')
LABELS = {'ultra':'ULTra','bham':'BHaM','slow':'慢速','normal':'常速','fast':'快速'}
NAMES = ['完整模型','移除局部时间卷积','移除门控通道分支','移除两个编码块','仅取窗末特征','改用全批次 MSE']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows, configs):
    index = {(r['dataset'],r['subject'],int(r['seed']),r['group'],r['speed']):r for r in rows}
    if len(index) != 2400 or len(rows) != len(index):
        raise ValueError('Unexpected metric grid')
    summary, paired = [], []
    for name,cfg in configs.items():
        people = cfg['subjects']
        n = len(people)
        draws = np.random.default_rng(SPEC['statistics_seed']).integers(n, size=(SPEC['bootstrap'],n))
        for v in (('slow','normal','fast') if name == 'ultra' else ('slow','fast')):
            for group in GROUPS:
                vec = np.array([[[float(index[name,s,k,group,v][m]) for m in METRICS]
                                 for k in cfg['seeds']] for s in people]).mean(1)
                if not np.isfinite(vec).all():
                    raise ValueError((name,v,group))
                row = dict(dataset=name, group=group, speed=v, subjects=n)
                for j,m in enumerate(METRICS):
                    x = vec[:,j]
                    row[m] = x.mean()
                    row[m+'_lo'],row[m+'_hi'] = np.percentile(x[draws].mean(1), [2.5,97.5])
                summary.append(row)
                if group == 'Full':
                    full = vec
                    continue
                for j,m in enumerate(METRICS):
                    d = (vec[:,j]-full[:,j]) * (-1 if m=='r2' else 1)
                    lo,hi = np.percentile(d[draws].mean(1), [2.5,97.5])
                    paired.append(dict(dataset=name, group=group, speed=v, metric=m, subjects=n,
                                       diff=d.mean(), low=lo, high=hi, full_better=int((d>0).sum()),
                                       p=signed_rank(d) if j==0 else '', holm=''))
    tests = [r for r in paired if r['metric']=='rmse']
    if (len(summary),len(paired),len(tests)) != (30,75,25):
        raise ValueError('Missing comparisons')
    for r,p in zip(tests,holm([r['p'] for r in tests])):
        r['holm'] = float(p)
    return summary, paired


def compare_losses(rows, configs, metric='r2'):
    """Use the same two Holm families as the archived default vs MSE comparison."""
    grid = {(r['dataset'], r['subject'], int(r['seed']), r['speed'], r['group']):float(r[metric])
            for r in rows if r['group'] in ('Full','A5')}
    if len(grid) != 800:
        raise ValueError('Missing Full or A5 scores')
    tests = []
    for name,cfg in configs.items():
        speeds = ['slow','normal','fast'] if name=='ultra' else ['slow','fast']
        n = len(cfg['subjects'])
        sample = np.random.default_rng(SPEC['statistics_seed']).integers(n,size=(SPEC['bootstrap'],n))
        full,a5 = [np.array([[[grid[name,s,k,v,g] for v in speeds] for k in cfg['seeds']]
                             for s in cfg['subjects']]).mean(1) for g in ('Full','A5')]
        for j,v in enumerate(speeds+['overall']):
            x,y = [(a.mean(1) if v=='overall' else a[:,j]) for a in (full,a5)]
            d = x-y if metric=='r2' else y-x
            lo,hi = np.percentile(d[sample].mean(1),[2.5,97.5])
            tests.append(dict(dataset=name, speed=v, full=x.mean(), mse=y.mean(), diff=d.mean(),
                              low=lo, high=hi, full_better=int((d>0).sum()), subjects=n, p=signed_rank(d)))
    for overall in (False, True):
        family = [t for t in tests if (t['speed']=='overall')==overall]
        for t,p in zip(family,holm([t['p'] for t in family])):
            t['holm'] = float(p)
    return tests


def evaluate(run):
    torch.set_num_threads(1)
    if (run/'evaluation.json').exists():
        raise FileExistsError(run)
    cfgs, sources, hashes = protocol()
    record = u.read_json(run/'manifest.json')
    if hashes != record['hashes'] or cfgs != record['configs'] or SPEC != record['spec']:
        raise ValueError('Protocol changed')
    archived = {(r['dataset'],r['subject'],int(r['seed']),r['speed'],archived_loss(r['loss'])):r
                for r in read(MSE/'metrics.csv')}
    checks, selected_steps, rows, samples = {}, {}, [], {}
    worst, discrepancy = {n:0. for n in cfgs}, {n:0. for n in cfgs}
    for split in ('val','test'):
        if split == 'test' and len(checks) != 1020:
            raise ValueError('Incomplete validation grid')
        for name,cfg in cfgs.items():
            torch.use_deterministic_algorithms(name=='ultra')
            ref,old,_,speeds = context(name)
            nets = {g:network(g,[0.,0.],[1.,1.],1.).cuda().eval() for g in GROUPS}
            for s in cfg['subjects']:
                data = pool(name,old,cfg,s,['train','val'] if split=='val' else ['test'])
                part = data[split]
                if split=='test':
                    for v in speeds:
                        t,y = part[v]['time'],part[v]['y']
                        if len(t)!=len(y) or not np.all(np.diff(t)>0) or not np.isfinite(y).all():
                            raise ValueError((s,v))
                        samples[f'{name}/{s}/{v}'] = array_hash(t,y)
                for k in cfg['seeds']:
                    if split=='val':
                        plan = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)
                    for g in GROUPS:
                        path,digest = location(run,sources,name,s,k,g)
                        key = path.relative_to(ROOT).as_posix()
                        z,h = load(path, digest if split=='val' else checks[key])
                        if split=='val':
                            step,err = validate(nets[g],z,s,k,g,plan,part,speeds,name)
                            checks[key],selected_steps[key] = h,step
                            worst[name] = max(worst[name],err)
                            continue
                        step,state,_ = selected(z,g)
                        if step != selected_steps[key]:
                            raise ValueError(key)
                        pred = predict(nets[g],state,part,speeds,1.,name)
                        for v in speeds:
                            stats = scores(part[v]['y'],pred[v])
                            a = archived[name,s,k,v,'MSE' if g=='A5' else DEFAULT_LOSS]
                            if stats['windows']!=int(a['windows']):
                                raise ValueError((key,v))
                            if g=='Full' or (g=='A5' and name=='bham'):
                                delta = abs(stats['rmse']-float(a['mixed']))
                                discrepancy[name] = max(discrepancy[name],delta)
                                if delta > 1e-7:
                                    raise ValueError((key,v,delta))
                            rows.append(dict(dataset=name,subject=s,seed=k,group=g,speed=v,
                                             step=step,windows=stats['windows'],target_rms=stats['rmse']/stats['nrmse'],
                                             **{m:stats[m] for m in METRICS}))
            print(split,name,worst[name],discrepancy[name],flush=True)
    summary, paired = summarize(rows,cfgs)
    outputs = {}
    with TemporaryDirectory(dir=run) as tmp:
        for stem,items in [('metrics',rows),('summary',summary),('paired',paired),
                           ('loss_r2',compare_losses(rows,cfgs)),('loss_nrmse',compare_losses(rows,cfgs,'nrmse'))]:
            f = Path(tmp)/(stem+'.csv')
            write_csv(f,items)
            outputs[f.name] = u.sha256(f)
            dst = run/f.name
            if dst.exists():
                if u.sha256(dst)!=outputs[f.name]:
                    raise ValueError(f'Conflicting output {dst}')
            else:
                f.rename(dst)
        audit = dict(outputs=outputs,checkpoints=checks,test_samples=samples,validation_max=worst,
                     reuse_rmse_max=discrepancy,manifest=u.sha256(run/'manifest.json'),
                     evaluator=u.sha256(Path(__file__)))
        out = Path(tmp)/'evaluation.json'
        u.write_json(out,audit)
        out.rename(run/out.name)


def render(run, summary, paired, audit, r2tests, ntests):
    table = {(r['dataset'],r['group'],r['speed']):r for r in summary}
    tests = [r for r in paired if r['metric']=='rmse']
    sig = [r for r in tests if float(r['holm'])<.05]
    wins = sum(float(r['diff'])>0 for r in sig)
    heading = '## GTCA-Net（默认损失）消融实验（5,000 步上限）'
    lines = [heading,'',
        '按[消融实验方案](../ULTra与BHaM跨速度肌电解码_GTCA_5000步消融实验方案.md)比较六组混训模型。'
        'Full 和 A1–A4 使用相同的默认损失参考误差，A5 保留完整网络并改用全批次 MSE。'
        '六组共用同一受试者的肌电标准化参数、数据划分和逐步抽样索引。'
        '每人先平均种子 0–4 的指标，再按受试者等权平均。RMSE 单位为 rad/s，NRMSE 以该测试段角速度 RMS 为分母。','',
        f'25 项逐档 RMSE 配对比较中，Holm 校正后有 {wins} 项 Full 误差显著更低，'
        f'{len(sig)-wins} 项变体误差显著更低，{25-len(sig)} 项差异未达显著。','',
        '下表每格依次列出 RMSE / NRMSE / R²。粗体为该档最优的单项均值。','']
    for name,speeds in [('ultra',['slow','normal','fast']),('bham',['slow','fast'])]:
        lines.extend([f'### {LABELS[name]} 混训精度','',
                      '| 编号 | 配置 | '+' | '.join(LABELS[v] for v in speeds)+' |',
                      '| --- | --- |'+' ---: |'*len(speeds)])
        for group,label in zip(GROUPS,NAMES):
            cells = []
            for v in speeds:
                values = []
                for m in METRICS:
                    best = (max if m=='r2' else min)(float(table[name,g,v][m]) for g in GROUPS)
                    val = float(table[name,group,v][m])
                    txt = f'{val:.5f}'
                    values.append(f'**{txt}**' if best==val else txt)
                cells.append(' / '.join(values))
            lines.append(f'| {group} | {label} | '+' | '.join(cells)+' |')
        slow = [r for r in tests if r['dataset']==name and r['speed']=='slow']
        largest = max(slow,key=lambda r:abs(float(r['diff'])))
        d = float(largest['diff'])
        changes = '、'.join(f"{float(table[name,'A5',v]['rmse'])-float(table[name,'Full',v]['rmse']):+.5f}" for v in speeds)
        lines.extend(['',f"慢速档中，{largest['group']} 与 Full 的 RMSE 均值差绝对值最大"
                      f"（变体减 Full 为 {d:+.5f} rad/s，校正 p = {float(largest['holm']):.5f}）。"
                      f"改用 MSE 后，{'、'.join(LABELS[v] for v in speeds)}的 RMSE 变化依次为 {changes} rad/s。",''])
    lines.extend(['### 各变体相对 Full 的配对差','',
                  '正差表示 Full 误差更低。按受试者进行双侧精确 Wilcoxon 符号秩检验，'
                  '两库共 5 档 × 5 个变体统一 Holm 校正，粗体标记校正 p < 0.05。'
                  '逐项 95% 区间来自 10,000 次配对重抽样（种子 20261221）。','',
                  '| 数据集 | 速度 | 变体 | RMSE 均值差 [95% CI] | Full 更优人数 | 原始 p | Holm p |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: |'])
    for r in tests:
        p = float(r['holm'])
        hp = f'**{p:.5f}**' if p<.05 else f'{p:.5f}'
        lines.append(f"| {LABELS[r['dataset']]} | {LABELS[r['speed']]} | {r['group']} | "
                     f"{float(r['diff']):+.5f} [{float(r['low']):.5f}, {float(r['high']):.5f}] | "
                     f"{r['full_better']}/{r['subjects']} | {float(r['p']):.5f} | {hp} |")
    lines.extend(['','### 统一输入标准化后的默认损失与 MSE 混训 R²','',
                  '以 Full 减 A5 衡量默认损失带来的变化。双侧精确 Wilcoxon 检验按五个逐档比较和两个整体比较分别作 Holm 校正。'
                  '两组共用相同的肌电均值与标准差，ULTra 使用本轮 A5 结果。','',
                  '| 数据集 | 速度 | 默认损失 | MSE | R² 差 [95% CI] | 默认损失更优人数 | Holm p |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |'])
    for r in r2tests:
        speed = LABELS.get(r['speed'],'整体')
        hp = f"{r['holm']:.5f}"
        if r['holm'] < .05:
            hp = '**'+hp+'**'
        lines.append(f"| {LABELS[r['dataset']]} | {speed} | {r['full']:.5f} | {r['mse']:.5f} | "
                     f"{r['diff']:+.5f} [{r['low']:.5f}, {r['high']:.5f}] | "
                     f"{r['full_better']}/{r['subjects']} | {hp} |")
    lines.extend(['','### 统一输入标准化后的默认损失与 MSE 混训 NRMSE','',
                  '差值取 A5 减 Full，正值表示默认损失误差更低。NRMSE 单独按五个逐档比较和两个整体比较分别校正。','',
                  '| 数据集 | 速度 | 默认损失 | MSE | NRMSE 差 [95% CI] | 默认损失更优人数 | Holm p |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |'])
    for r in ntests:
        speed = LABELS.get(r['speed'],'整体')
        hp = f"{r['holm']:.5f}"
        if r['holm'] < .05:
            hp = '**'+hp+'**'
        lines.append(f"| {LABELS[r['dataset']]} | {speed} | {r['full']:.5f} | {r['mse']:.5f} | "
                     f"{r['diff']:+.5f} [{r['low']:.5f}, {r['high']:.5f}] | "
                     f"{r['full_better']}/{r['subjects']} | {hp} |")
    url = '../../'+run.relative_to(ROOT).as_posix()
    lines.extend(['','### 消融数据核查','',
        '复用 170 个 Full 和 110 个 BHaM A5 检查点。新训 680 个结构变体和 60 个 ULTra A5 模型。'
        '本节 ULTra A5 直接使用 Full 的输入统计量，上文历史 MSE 使用另一种浮点求和方式，原值保留。'
        '已复核 1,020 个模型在前 5,000 步内的选步和 2,400 条逐档测试指标。'
        f"验证 MSE 最大复算绝对差为 {max(audit['validation_max'].values()):.3g} (rad/s)²，"
        f"复用模型的测试 RMSE 最大复算绝对差为 {max(audit['reuse_rmse_max'].values()):.3g} rad/s。",'',
        ' · '.join(f'[{label}]({url}/{file})' for label,file in [
            ('运行清单','manifest.json'),('逐种子指标','metrics.csv'),('均值及区间','summary.csv'),
            ('三项指标配对差','paired.csv'),('损失函数 R² 检验','loss_r2.csv'),
            ('损失函数 NRMSE 检验','loss_nrmse.csv'),('核查记录','evaluation.json')])])
    return '\n'.join(lines)+'\n'


def publish(run):
    audit = u.read_json(run/'evaluation.json')
    if audit['manifest'] != u.sha256(run/'manifest.json'):
        raise ValueError('Changed manifest')
    for file,digest in audit['outputs'].items():
        if u.sha256(run/file)!=digest:
            raise ValueError(file)
    rows = read(run/'metrics.csv')
    configs = u.read_json(run/'manifest.json')['configs']
    summary,paired = summarize(rows,configs)
    r2tests = compare_losses(rows,configs)
    ntests = compare_losses(rows,configs,'nrmse')
    for file,items in [('summary.csv',summary),('paired.csv',paired),('loss_r2.csv',r2tests),('loss_nrmse.csv',ntests)]:
        if read(run/file) != [{k:str(v) for k,v in r.items()} for r in items]:
            raise ValueError(f'Failed roundtrip: {file}')
    section = render(run,summary,paired,audit,r2tests,ntests)
    report = ROOT/SPEC['report']
    original = report.read_bytes()
    text = original.decode('utf-8-sig').replace('\r\n','\n')
    if section.strip() in text:
        return
    if section.splitlines()[0] in text:
        raise ValueError('A different ablation section already exists')
    newline = '\r\n' if b'\r\n' in original else '\n'
    addition = ('\n\n'+section).replace('\n',newline).encode('utf-8')
    if report.read_bytes()!=original:
        raise ValueError('Report changed concurrently')
    with report.open('ab') as f:
        f.write(addition)
    if report.read_bytes()!=original+addition:
        raise ValueError('Check report append')
    print('Verified and appended',report,flush=True)
