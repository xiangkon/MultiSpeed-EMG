"""Run with the pt Python interpreter. All times use the original trial clock."""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Record

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, find_peaks, savgol_filter, sosfiltfilt

from plot_style import STYLE, TEXT, AXIS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.preprocessing.ultra_motion_ranges import load_trial
from src.preprocessing.ultra_emg import read_emg
from src.ultra_speed_decoding.data import SUFFIXES

DATA = ROOT / "datasets/ULTra-MoCap"
STEM = "Fig03_activation_patterns"


def trials():
    cfg = json.loads((DATA / "dataset_config.json").read_text(encoding="utf8"))
    section = cfg["effective_motion"]
    ids = sorted(set(section["subjects"]) - set(cfg["excluded_subjects"]))
    if section["review_status"] != "confirmed" or ids != [f"P{i:02}" for i in range(2,14)]:
        raise ValueError("Check cohort and effective motion configuration")
    for subject in ids:
        records = section["subjects"][subject]["trials"]
        group = []
        for name, rec in records.items():
            speed = name.split("_")[-1].lower()
            if rec["review_status"] != "confirmed" or speed not in SUFFIXES:
                raise ValueError(name)
            d = load_trial(DATA, subject, name)
            ik = slice(rec["ik_start_row"]-1, rec["ik_end_row"])
            em = slice(rec["emg_start_row"]-1, rec["emg_end_row"])
            t, a = d["time"][ik], d["angle"][ik]
            et = d["emg_time"][em]
            np.testing.assert_allclose(et[::20], t, atol=1e-8, rtol=0)
            np.testing.assert_allclose(np.diff(t), .01, atol=1e-8)
            v = savgol_filter(np.deg2rad(a), 21, 3, deriv=1, delta=.01)
            raw = read_emg(d["paths"]["raw_emg"], dict(sample_rate_hz=2000, samples_per_frame=20))[2]
            bp = sosfiltfilt(butter(4, [20,450], fs=2000, btype="bandpass", output="sos"),
                             raw[em,:2]*1e6, axis=0)
            env = np.array([sosfiltfilt(butter(4, hz, fs=2000, output="sos"),
                                         abs(bp), axis=0) for hz in (10,8,12)])
            group.append(Record(id=subject, name=name, speed=speed, paths=d["paths"],
                                t=t, a=a, v=v, et=et, env=env, bp=bp))
        ref = np.percentile(np.vstack([d.env[0] for d in group]), 99, axis=0)
        for d in group:
            d.ref = ref
            d.env /= ref
            d.b, d.tr = d.env[0].T
            d.floor = np.percentile(d.env[0], 10, axis=0)
            yield d


def movements(d):
    u = -d.v
    peaks = find_peaks(u, prominence=.5, distance=25, height=.6)[0]
    for p in peaks:
        cut = max(.1, .05*u[p])
        i, j = p, p
        while i and u[i] > cut:
            i -= 1
        while j < len(u)-1 and u[j] > cut:
            j += 1
        if i < 40 or j+40 >= len(u) or p != i+np.argmax(u[i:j+1]):
            continue
        amp = d.a[i]-d.a[j]
        if amp < 35 or j-i < 15:
            continue
        rev = np.flatnonzero(d.v[j:] > max(.3,.1*u[p]))
        gap = rev[0] if len(rev) else len(u)-j
        sub = find_peaks(u[i:j+1], prominence=.12*u[p])[0]
        yield Record(d=d,i=i,p=p,j=j,amp=amp,gap=gap,sub=len(sub))


def peaks(y, floor):
    idx, info = find_peaks(y, distance=100, prominence=.055, height=floor+.075)
    return dict(zip(idx, info["prominences"]))


def score(x):
    d = x.d
    i,p,j = (20*k for k in (x.i,x.p,x.j))
    b,t = d.b,d.tr
    fb,ft = d.floor
    x.seq = None
    x.fast = -np.inf
    y = t[i:j]
    x.active = y > ft+.05
    bounds = np.flatnonzero(np.diff(np.r_[False,x.active,False])).reshape(-1,2)
    left,right = max(bounds,key=lambda z:z[1]-z[0],default=(0,0))
    x.span = (i+left,i+right)
    x.slow = (x.active.mean()+2*(right-left)/len(y)+2*(np.mean(y)-ft) - 4*np.mean(b[i:j])
              - np.max(b[i-200:j+200]) - .6*(x.sub-1) - .3*max(0,np.max(y)-.8)
              - .5*np.std(y) + min(x.gap,16)/60)
    if x.sub != 1 or x.gap < 8 or x.amp < 75:
        return
    tp = peaks(t[i-360:j+320], ft)
    bp = peaks(b[i-360:j+320], fb)
    tp = {k+i-360:v for k,v in tp.items()}
    bp = {k+i-360:v for k,v in bp.items()}
    for h,prom in bp.items():
        if not p < h < j-60 or d.v[h//20+1] <= d.v[h//20-1]:
            continue
        if b[h] < .8*max(b[i:j]) or min(b[h:j+80]) > fb+.5*(b[h]-fb):
            continue
        for a,pa in tp.items():
            if not i-280 <= a < p or h-a < 120 or t[a] < .75*max(t[i-280:p]):
                continue
            for c,pc in tp.items():
                if not max(j-240,h+120) <= c <= min(j+160,j+20*x.gap-140):
                    continue
                depth = min(t[a],t[c])-min(t[a:c])
                if depth < .08:
                    continue
                seq = (a,h,c)
                shifts = []
                for env in d.env[1:]:
                    for k,l in zip(seq,(1,0,1)):
                        near = find_peaks(env[k-300:k+301,l],prominence=.035)[0]
                        shifts.append(min([abs(m-300) for m in near] or [999]))
                if max(shifts)>60:
                    continue
                overlap = np.mean(b[p:j] > fb+.5*(b[h]-fb))
                sep = 1-(t[h]-ft)/(min(t[a],t[c])-ft)
                rebound = max(b[j:j+200])
                s = (min(pa,pc,.6)*2 + min(prom,.45)*3 + sep + min(overlap,.4)
                     - max(0,rebound-b[h]) * 3 - max(b[i-240:a+60])
                     + min(x.gap,20)/30 - abs(c-j)/400 - max(shifts)/120
                     - max(0,max(t[a+100:c-100])-min(t[a],t[c])))
                s -= 2*max(b[a-70:a+100]) + max(t[a+100:c-100]) + 2*max(0, .2-sep)
                if sep < .4:
                    continue
                s += 4*min(pa,pc,prom)
                if s > x.fast:
                    x.fast,x.seq,x.shift,x.sep,x.prom,x.overlap = s,seq,max(shifts),sep,(pa,prom,pc),overlap


def rank():
    rows = []
    for d in trials():
        for x in movements(d):
            score(x)
            rows.append(x)
    pool = {speed:[x for x in rows if x.d.speed==speed] for speed in SUFFIXES}
    pairs = []
    for f in pool["fast"]:
        if f.seq is None:
            continue
        for s in pool["slow"]:
            if (s.d.id != f.d.id or s.gap < 8 or s.sub != 1 or s.amp < 75
                    or s.j-s.i < 1.35*(f.j-f.i) or s.d.v[s.p] < .8*f.d.v[f.p]):
                continue
            delta = abs(s.amp-f.amp) + sum(abs(s.d.a[k]-f.d.a[l]) for k,l in [(s.i,f.i),(s.j,f.j)])
            pairs.append((f.fast + .65*s.slow + 2*s.active.mean() - delta/55,s,f))
    best = {}
    for item in sorted(pairs,key=lambda r:-r[0]):
        best.setdefault(id(item[2]),item)
    return pool,list(best.values())


# Darker line shades of the Figure 2 blue and orange fills on white.
BLUE, ORANGE, INK = "#326FA6", "#CF671C", "#343D45"


def window(x):
    before = max(10,x.i-x.seq[0]//20+3) if x.d.speed == 'fast' else 10
    return x.i-before, x.j+10


def instant(f):
    d = f.d
    h = f.seq[1]
    # Choose a measured IK frame with strong biceps activity and clear slowing.
    frames = np.arange(f.p+1, f.j)
    valid = frames[
        (d.v[frames]<0) & (d.v[frames]>d.v[frames-1]) & (d.v[frames+1]>d.v[frames])
        & (abs(20*frames-h)<=90) & (d.b[20*frames]>=.65*d.b[h])]
    return valid[np.argmax(d.v[valid+1]-d.v[valid-1])]


def draw(s,f):
    fig,axes = plt.subplots(3,2,sharex="col",figsize=(7.4,4.75))
    fig.subplots_adjust(left=.11,right=.976,bottom=.115,top=.912,wspace=.19,hspace=.13)
    for ax,label in zip(axes[:,0],["Angular velocity\n(rad/s)","Triceps EMG\n(a.u.)","Biceps EMG\n(a.u.)"]):
        ax.set_ylabel(label)
    fig.align_ylabels(axes[:,0])
    for col,x in enumerate((s,f)):
        d = x.d
        start,end = window(x)
        zero = d.t[x.i]
        v,t,b = axes[:,col]
        v.set_title(("(a) Slow","(b) Fast")[col]+" elbow extension",pad=7)
        v.set_xlim(d.t[start]-zero,d.t[end]-zero)
        v.axhline(0,color="#9BAFBE",lw=.75)
        v.plot(d.t[start:end+1]-zero,d.v[start:end+1],color=INK,lw=1.55)
        v.set_ylim(d.v[x.p]*1.15,max(.45*-d.v[x.p],1.25*max(d.v[start:end+1])))
        v.text(.14,.91,"Extension (−)",transform=v.transAxes,va="top",fontsize=8,color=INK)
        sl = slice(start*20,end*20+1)
        for ax,y,color in [(t,d.tr,BLUE),(b,d.b,ORANGE)]:
            ax.plot(d.et[sl]-zero,y[sl],lw=1.55,color=color)
        b.set_xlabel("Time (s)",labelpad=3)
        if col:
            peak,stop = d.t[[x.p,x.j]]-zero
            k = instant(f)
            tt = d.t[k]-zero
            for ax in (v,t,b):
                ax.axvspan(peak,stop,color="#F69B37",alpha=.14,lw=0,zorder=0)
                ax.axvline(tt,ymax=.78 if ax is v else 1,ls=(0,(3,2.5)),color="#787C80",lw=.8,zorder=1)
            v.text((peak+stop)/2,.91,"Deceleration",transform=v.get_xaxis_transform(),
                   ha="center",va="top",fontsize=8,color="#994A12",weight="bold")
            for ax,y,color in [(v,d.v[k],INK),(b,d.b[20*k],ORANGE)]:
                ax.plot(tt,y,"o",ms=4.7,mec="white",mew=.7,color=color)
            for n,(idx,ax,y,label,color) in enumerate(zip(x.seq,(t,b,t),(d.tr,d.b,d.tr),
                                                          ("AG1","ANT","AG2"),(BLUE,ORANGE,BLUE)),1):
                pos = d.et[idx]-zero
                dx = [max(12,25-(pos+.1)*200/(stop+.2)),-21,13][n-1]
                ax.annotate(label,(pos,y[idx]),xytext=(dx,12),textcoords="offset points",
                            ha="center",fontsize=8.5,color=color,weight="bold",
                            arrowprops=dict(arrowstyle="-",lw=.7,color=color,shrinkB=1))
                ax.annotate(str(n),(pos,y[idx]),xytext=(dx-17,15),textcoords="offset points",
                            ha="center",va="center",fontsize=7.5,weight="bold",color="white",
                            bbox=dict(boxstyle="circle,pad=.18",facecolor=color,edgecolor="none"))
    for row in (1,2):
        values = np.concatenate([ax.lines[0].get_ydata() for ax in axes[row]])
        lo,hi = min(values),max(values)
        for ax in axes[row]:
            ax.set_ylim(min(0,lo)-.035*hi,hi*1.5)
    ax = axes[1,0]
    l,r = s.d.et[list(s.span)]-s.d.t[s.i]
    y = .78*ax.get_ylim()[1]
    ax.plot([l,l,r,r],[.94*y,y,y,.94*y],lw=1,color=BLUE)
    ax.text(np.clip((l+r)/2,-.1+.30*(ax.get_xlim()[1]+.1),ax.get_xlim()[1]-.30*(ax.get_xlim()[1]+.1)),
            y*1.055,"Sustained activation",fontsize=8.3,ha="center",color=BLUE,weight="bold")
    return fig


def metadata(x):
    d = x.d
    row = dict(dataset="ULTra-MoCap",subject=d.id,speed=d.speed,trial=d.name,
               **{k:v.relative_to(ROOT).as_posix() for k,v in d.paths.items()},
               start_s=d.t[x.i],end_s=d.t[x.j],duration_s=(x.j-x.i)/100,
               start_deg=d.a[x.i],end_deg=d.a[x.j],excursion_deg=x.amp,
               peak_rad_s=d.v[x.p],peak_s=d.t[x.p],biceps_p99_uv=d.ref[0],triceps_p99_uv=d.ref[1],
               AG1_s="",ANT_s="",AG2_s="",guide_s="",guide_rad_s="",
               sustained_start_s="",sustained_end_s="")
    if d.speed=="fast":
        a,h,c = d.et[list(x.seq)]
        k = instant(x)
        row.update(AG1_s=a,ANT_s=h,AG2_s=c,guide_s=d.t[k],guide_rad_s=d.v[k])
    else:
        row.update(sustained_start_s=d.et[x.span[0]],sustained_end_s=d.et[x.span[1]])
    return {k:round(float(v),7) if not isinstance(v,str) else v for k,v in row.items()}


def report(pool,pairs,out):
    _,s,f = pairs[0]
    d = f.d
    a,h,c = f.seq
    k = instant(f)
    st = s.d
    m = slice(s.i*20,s.j*20)
    summary = []
    for name,rows in pool.items():
        n = sum(x.seq is not None for x in rows)
        duration = np.median([(x.j-x.i)/100 for x in rows])
        summary.append(f"| {name} | {len(rows)} | {duration:.2f} | {n} | {n/len(rows):.2%} |")
    candidates = []
    for n,(value,l,r) in enumerate(pairs[:6],1):
        candidates.append(f"| {n} | {r.d.id} | {l.d.t[l.i]:.2f} | {r.d.t[r.i]:.2f} | {value:.2f} |")
    quality = []
    for idx,ch in zip((a,h,c),(1,0,1)):
        z = d.bp[idx-40:idx+40,ch]
        quality.append(f"{np.max(z**2)/np.sum(z**2):.1%}")
    zc = f.j + np.flatnonzero(d.v[f.j:]>=0)[0]
    body = f"""# Figure 3　不同运动速度下伸肘运动的肌肉激活

## 推荐第 1 组（{d.id}）

慢速屈曲角从 {st.a[s.i]:.1f}° 降到 {st.a[s.j]:.1f}°，快速从 {d.a[f.i]:.1f}° 降到 {d.a[f.j]:.1f}°。两次起点接近，幅度相差 {abs(f.amp-s.amp):.1f}°。图中各列以伸肘阈值起点为 0 s，试次原始时间见 CSV。两列同一肌肉共用纵轴，肌肉之间的数值不能直接比较。

慢速伸肘中，肱三头肌超过本试次背景加 0.05 的时间占 {s.active.mean():.1%}，最长连续段为 {st.et[s.span[0]]:.4f}–{st.et[s.span[1]]:.4f} s。肱二头肌在伸肘期间平均为 {st.b[m].mean():.3f} a.u.，图左端较大的峰在运动起点之前。肱三头肌活动有起伏，只能称为局部持续激活。

快速伸肘的三个候选峰依次为 {d.et[a]:.4f}、{d.et[h]:.4f}、{d.et[c]:.4f} s。突出度分别为 {', '.join(f'{v:.3f}' for v in f.prom)} a.u.，改变低通截止频率后最大峰位偏差为 {f.shift/2:.1f} ms。各峰中心 40 ms 内最大单点占带通能量的比例依次为 {'、'.join(quality)}，用于核查孤立尖峰。启动附近两肌共同激活，AG1 也可能参与前一屈肘的制动。AG2 早于运动终点 {(20*f.j-c)/2:.1f} ms。三处标记指示候选峰序，不能从这组周期运动单独确定制动及稳定力矩，或认定为纯粹单相与典型三相的转换。

**减速对应关系**　速度幅值在 {d.t[f.p]:.3f} s 达峰（{d.v[f.p]:.3f} rad/s），橙色区间止于 {d.t[f.j]:.3f} s。ANT 峰晚于速度峰 {(h-20*f.p)/2:.1f} ms。虚线处（{d.t[k]:.3f} s）肱二头肌仍为该峰的 {d.b[20*k]/d.b[h]:.1%}，前后各 10 ms 的角速度依次为 {d.v[k-1]:.3f}、{d.v[k]:.3f}、{d.v[k+1]:.3f} rad/s。此时肘仍在伸展，速度幅值减小。首次非负角速度出现在 {d.t[zc]:.3f} s，ANT 后包络在伸肘结束前降至 {min(d.b[h:f.j*20]):.3f} a.u.。这支持减速期活动与下一次屈肘启动在时间上分离。

## 数据与筛选

按 datasets/ULTra-MoCap/dataset_config.json 的确认区间及排除名单，读取 P02–P13 共 36 条肘屈伸试次。项目 load_trial 核对光学标记、IK、肌电帧和子帧，每 20 个肌电点与一个 IK 时刻对齐。右肘屈曲角转弧度后按 100 Hz、21 帧三阶 Savitzky–Golay 求导，伸肘为负。2000 Hz 原始 IM EMG4（肱二头肌）和 IM EMG5（肱三头肌）由 V 转 μV，四阶 Butterworth 20–450 Hz 双向带通、全波整流、四阶双向 10 Hz 低通。8、12 Hz 并行核查。未叠加工频陷波，未复滤已有包络，保留低通微小下冲。按人、按肌肉合并慢常快三档有效区间取 10 Hz 包络 P99，不截顶。仅作展示，无训练或评价划分。

在负角速度取反后检测高度 ≥0.6、突出度 ≥0.5 rad/s、间隔 ≥250 ms 的峰，向两侧寻找首次低于或等于峰值 5%（下限 0.1 rad/s）的帧，减少近零抖动的影响。保留区间内最高峰，角度下降 ≥35°、时长 ≥150 ms、两端距记录边界 ≥400 ms。图中前后各留 100 ms，较早 AG1 另留至少 30 ms 峰前时间。

| 档位 | 检出伸肘 | 时长中位数 (s) | 候选峰序 | 占检出伸肘比例 |
|---|---:|---:|---:|---:|
{chr(10).join(summary)}

候选要求幅度 ≥75°，速度突出度达主峰 12% 的峰只有一个，结束至正向速度超过 max(0.3 rad/s, 峰速幅值的 10%) 至少 80 ms。以试次 P10 估计背景，包络峰至少高出背景 0.075 a.u.、突出度 ≥0.055 a.u.、同肌间隔 ≥50 ms。AG1 位于起点前 140 ms 至速度峰之间，ANT 位于减速期且距离终点超过 30 ms，AG2 位于终点前 120 ms 至后 80 ms，距下一明显屈肘至少 70 ms。相邻异肌峰至少相隔 60 ms。两次肱三头肌峰间谷深 ≥0.08，ANT 处肱三头肌扣背景后不超过较小峰的 60%。肱二头肌须在结束后 40 ms 内已回落至少一半。8 和 12 Hz 下均需在 ±30 ms 内找到突出度 ≥0.035 的局部峰。时间窗考虑快速动作的实测时长和 10 Hz 包络的时间分辨率。

同一人慢速时长至少为快速的 1.35 倍，峰速幅值至多为快速的 80%。综合峰突出度、谷深、减速半高覆盖率、平滑稳定性、共同激活、慢速连续性与起止角及幅度差排序。每个快速片段仅保留最高分搭配。阈值与权重取自本次探索，分数仅供选图。预览在 Fig03_candidates 中按序编号。

| 排名 | 受试者 | 慢速起点 (s) | 快速起点 (s) | 配对得分 |
|---|---|---:|---:|---:|
{chr(10).join(candidates)}

表中数量为形态初筛命中数，未逐条确认生理机制，典型三相发生率未知。ULTra 已找到同人配对，未扩展到 BHaM。复现命令为 `conda run -n pt python scripts/figures/fig03_activation_patterns.py --out figures/Figure3_repeat`，指定新目录。流程 v1，确定性遍历，无随机抽样。

## 推荐图注

**图 3　慢速与快速伸肘时的肌电活动示例。** 同一受试者的慢速伸肘中可见一段持续的肱三头肌活动。快速伸肘中标出肱三头肌、肱二头肌、肱三头肌的候选峰序（AG1、ANT、AG2）。阴影从伸肘速度幅值达峰延续至运动终点。虚线处肱二头肌仍明显激活，肘关节仍在伸展并减速。时间以各次伸肘起点为零。

**Figure 3. Muscle activity during slow and fast elbow extension in one participant.** The bracket marks sustained triceps activity during slow extension. Labels indicate a candidate triceps–biceps–triceps peak sequence (AG1, ANT, AG2) during fast extension. Shading extends from peak extension speed to movement end. At the dashed line, biceps activity remains elevated while the elbow is still extending and slowing down. Time is relative to extension onset in each trial.

生理背景参考 Brown & Gilleard (1991), [doi:10.1007/BF00364466](https://doi.org/10.1007/BF00364466)。
"""
    (out/"Fig03_selection_report.md").write_text(body,encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"figures/Figure3")
    out = parser.parse_args().out
    if out.exists():
        parser.error("Choose a new output directory")
    pool,pairs = rank()
    if len(pairs)<6:
        raise ValueError("Review candidate coverage before exporting")
    plt.rcParams.update(STYLE)
    plt.rcParams["axes.grid"] = False
    previews = out/"Fig03_candidates"
    previews.mkdir(parents=True,exist_ok=False)
    for n,(_,s,f) in enumerate(pairs[:6],1):
        fig = draw(s,f)
        if n==1:
            for ext in ("png","svg","pdf"):
                fig.savefig(out/f"{STEM}.{ext}",dpi=600)
            with (out/"Fig03_selected_segments.csv").open("w",encoding="utf-8-sig",newline="") as file:
                rows = [metadata(x) for x in (s,f)]
                writer = csv.DictWriter(file,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        fig.savefig(previews/f"{n:02}_{s.d.id}_{s.d.t[s.i]:.2f}_{f.d.t[f.i]:.2f}.png",dpi=150)
        plt.close(fig)
    report(pool,pairs,out)
    print(out)


if __name__ == "__main__":
    main()



