"""生成换波损失分解及紧凑热点选址复验图。"""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load(path):
    """读取带字节顺序标记的账本。"""
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    """在统一百分比刻度下呈现方向损失及两种反馈条件的覆盖率。"""
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    rows = [r for r in load(ROOT / "换波逐波损失.csv") if r["policy"] == "mixed_persist"]
    names = ("移动或悬停", "目标方向", "目标方向内首跳")
    scores = [100 * np.mean([float(r[k]) for r in rows]) for k in ("timing", "direction", "route")]
    bars = left.barh(names, scores, color=["#91a5aa", "#126d66", "#91a5aa"], height=.45)
    left.invert_yaxis()
    left.bar_label(bars, fmt="%.2f", padding=5)
    left.set_xlim(0, 14)
    left.set_xlabel("第 2、3 波覆盖损失（百分点）")
    left.set_title("换波损失集中在目标方向", loc="left")
    left.grid(axis="x", alpha=.15)

    outputs = [load(ROOT / name / "结果总表.csv") for name in ("热点修复复验", "稀疏热点")]
    x = np.arange(len(outputs))
    series = (("e004", "E004 分阶段", "#8ea8b0"), ("geometry_switch", "纯粗图定向", "#cd995a"),
              ("focus", "粗图锚点＋在线地图", "#126d66"))
    for idx, (method, label, color) in enumerate(series):
        values = [100 * float(next(r for r in out if r["policy"] == method)["cov"]) for out in outputs]
        bars = right.bar(x+(idx-1)*.25, values, .22, label=label, color=color)
        right.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    right.set_ylim(0, 76)
    right.set_xticks(x, ["每批 15 条", "每批 4 条，丢包率 20%"])
    right.set_ylabel("全程用户时间覆盖率（%）")
    right.set_title("原热点新噪声复验", loc="left")
    right.grid(axis="y", alpha=.15)
    right.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(ROOT / "换波归因与热点修复.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
