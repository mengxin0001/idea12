"""绘制两城区稀疏反馈下的持久化覆盖收益和均值消融。"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    """读取按工况及策略分组的冻结实验表。"""
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    """将闭环覆盖百分点与同轨迹首动作损失分面展示。"""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    out=p.parse_args().out
    plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    x=np.arange(4)
    budgets=("dense","sparse","drop","extreme")
    data=(("波士顿","#176e67",-0.12),("剑桥","#927144",0.12))
    modes=("reset","history_mean","history_uncertainty","persist")
    for city,color,shift in data:
        folder=out/f"{city}闭环"
        pairs={v["budget"]:v for v in read(folder/"配对增益.csv")
               if (v["policy"],v["reference"],v["metric"])==("mixed_persist","mixed_reset","cov")}
        d=np.array([float(pairs[k]["delta"]) for k in budgets])
        lo=np.array([float(pairs[k]["lo"]) for k in budgets])
        hi=np.array([float(pairs[k]["hi"]) for k in budgets])
        left.errorbar(x+shift,d,yerr=[d-lo,hi-d],marker="o",ls="none",color=color,label=city,capsize=3)
        raw=read(folder/"同轨迹地图消融.csv")
        losses=[100*np.mean([float(z["first_action_loss"]) for z in raw
                             if z["budget"]=="drop" and z["forecast"]==mode]) for mode in modes]
        bars=right.bar(x+shift,losses,.22,label=city,color=color)
        right.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
    left.axhline(0,color="#777777",lw=1)
    left.set_xticks(x,["15条\n无丢包","4条\n无丢包","4条\n丢包20%","2条\n丢包40%"])
    left.set_ylabel("持久地图相对清空的全程收益（百分点）")
    left.set_title("历史地图收益随城区与反馈变化",loc="left")
    right.set_xticks(x,["逐波清空","仅历史均值","仅历史尺度","完整持久"])
    right.set_title("同轨迹回放 · 每批4条且丢包20%",loc="left")
    right.set_ylabel("18秒窗口首动作损失（百分点）")
    for ax in (left,right):
        ax.grid(axis="y",alpha=.16)
        ax.legend(frameon=False)
    fig.savefig(out/"跨城区持久地图对照.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":main()
