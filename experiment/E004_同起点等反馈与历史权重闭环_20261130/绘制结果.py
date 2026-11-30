"""绘制逐顺序持久化配对差值和换波同起点的可达服务参考。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    """从已核验的账本统计制图，按原始布局顺序展示差异。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    root=parser.parse_args().out
    with (root/"换波同机位可达服务.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    pairs=json.loads((root/"配对差与核验.json").read_text(encoding="utf-8"))["pairs"]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.0,4.4),layout="constrained",gridspec_kw={"width_ratios":[1.05,1]})
    schemes=[("新噪声三维","三维布局 0 / 1 / 2","#146b68"),("冻结热点45米","45 米热点 3 / 4 / 5","#ad592d")]
    for i,(suite,label,color) in enumerate(schemes):
        d=pairs[suite]["mixed_persist-mixed_reset"]
        for pos,val in enumerate(d["cov_seq"]):
            left.plot(val,pos+(i-.5)*.25,"o",color=color,label=label if pos==0 else None)
    left.set_yticks(range(6),["012 / 345","021 / 354","102 / 435","120 / 453","201 / 534","210 / 543"])
    left.axvline(0,color="#667477",lw=0.9)
    left.invert_yaxis()
    left.set_title("同一控制器保留历史后，各顺序增加了多少覆盖？",loc="left",fontsize=12)
    left.set_xlabel("全程覆盖差（百分点）");left.set_ylabel("两组各自的热点顺序")
    left.grid(axis="x",alpha=.15);left.legend(loc="lower right",frameon=False)
    positions=np.arange(4)
    selected=[(suite,h) for suite,_,_ in schemes for h in (10,60)]
    for shift,field,label,color in [(-.18,"actual","分阶段持久地图","#146b68"),(.18,"upper","同起点当前波全知","#8ca2ac")]:
        vals=[100*np.mean([float(r[field]) for r in rows if r["suite"]==s and int(r["horizon"])==h and r["policy"]=="mixed_persist"]) for s,h in selected]
        bars=right.bar(positions+shift,vals,.34,label=label,color=color)
        right.bar_label(bars,fmt="%.1f",fontsize=9,padding=2)
    right.set_xticks(positions,["三维\n前10秒","三维\n全60秒","45米\n前10秒","45米\n全60秒"])
    right.set_ylim(0,83);right.set_ylabel("第 2、3 波用户时间覆盖率（%）")
    right.set_title("从实际换波机位出发，还能改善多少？",loc="left",fontsize=12)
    right.grid(axis="y",alpha=.15);right.legend(frameon=False,loc="upper left",fontsize=9)
    fig.savefig(root/"持久化与换波服务.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
