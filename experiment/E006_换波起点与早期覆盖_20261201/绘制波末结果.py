"""绘制原稀疏热点转场前后的覆盖变化和分散布局的适用边界。"""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    """使用闭环均值生成可分享的中文结果图。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    out = p.parse_args().out
    with (out/"全组结果.csv").open(encoding="utf-8-sig") as f:
        result = {(r["suite"],r["method"]):r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.sans-serif":["Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig, (left,right) = plt.subplots(1,2,figsize=(11.3,4.25),layout="constrained")
    sparse = "稀疏原热点复验"
    variants = [("focus","E005 局部选址","#859ba2"),("tail_service","只顾本波尾窗","#d7a268"),
                ("reserve8","为换波预留","#176e67"),("announce8","提前公告","#796594")]
    periods = ["第2波整波","第3波前10秒","第3波整波"]
    for i,(policy,label,color) in enumerate(variants):
        means = [100*float(result[sparse,policy][k]) for k in ("w2","p10_w3","w3")]
        bars=left.bar(np.arange(3)+(i-1.5)*.18,means,.17,label=label,color=color)
        left.bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
    left.set_title("稀疏热点的本波代价与下一波收益",loc="left")
    left.set_xticks(np.arange(3),periods)
    left.set_ylabel("覆盖率（%）")
    left.set_ylim(0,82)
    left.legend(frameon=False,ncol=2,loc="upper center",fontsize=8)
    left.grid(axis="y",alpha=.15)
    suites = ["稀疏原热点复验","密集原热点复验","稀疏重组一","稀疏重组二","稀疏分散复验"]
    short = ["原热点 · 稀疏","原热点 · 密集","重组一 · 稀疏","重组二 · 稀疏","分散布局 · 稀疏"]
    deltas = [100*(float(result[s,"reserve8"]["cov"])-float(result[s,"focus"]["cov"])) for s in suites]
    b=right.barh(short,deltas,color=["#176e67" if x>=0 else "#bb7951" for x in deltas],height=.56)
    right.axvline(0,color="#819096",lw=.8)
    right.invert_yaxis()
    right.set_xlim(-1.2,4.25)
    right.bar_label(b,fmt="%+.2f",padding=5)
    right.set_title("全程收益随用户布局变化",loc="left")
    right.set_xlabel("相对 E005 的全程覆盖变化（百分点）")
    right.grid(axis="x",alpha=.15)
    fig.savefig(out/"波末选址结果.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
