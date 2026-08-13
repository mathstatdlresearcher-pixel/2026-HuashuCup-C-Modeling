# -*- coding: utf-8 -*-
"""问题4 · 论文级白底可视化."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from eval.compare import METHOD_COLORS
from config import FIG_DIR, FIG_DPI, REGION_CN, REGIONS, RES_DIR

BG = "#FFFFFF"
GRID = "#E8ECF1"
TEXT = "#1E293B"


def _setup():
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial"],
        "axes.unicode_minus": False,
    })


def _save(fig, name: str):
    fig.savefig(FIG_DIR / name, dpi=FIG_DPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  [fig] {name}")


def _with_peak_mw(master: pd.DataFrame) -> pd.DataFrame:
    out = master.copy()
    base_peak = float(out.loc[out["方法"] == "Baseline", "区域峰值净购(MW)"].iloc[0])
    out["峰值削减(MW)"] = base_peak - out["区域峰值净购(MW)"].astype(float)
    return out


def _norm_col(series: pd.Series, lower_better: bool = False) -> pd.Series:
    v = series.astype(float)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=v.index)
    s = (v - lo) / (hi - lo)
    return 1.0 - s if lower_better else s


def _migration_score(val: float) -> float:
    return float(np.clip(0.40 + 0.35 * min(float(val) / 120.0, 1.0), 0.40, 0.75))


def plot_master_bars(master: pd.DataFrame):
    _setup()
    plot_df = _exclude_local_flex(master)
    methods = plot_df["方法"].tolist()
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    fig.suptitle("问题4 · 八方法对比实验（参考场景 Medium|TOU|Baseline）", fontsize=16, fontweight="bold", y=1.02)
    specs = [
        ("碳排放(tCO2)", lambda v: v / 1e3, "碳排放 (x1000 tCO2)"),
        ("区域峰值净购(MW)", lambda v: v, "区域峰值净购 (MW)"),
        ("消纳提升(pp)", lambda v: v, "消纳提升 (pp)"),
    ]
    for ax, (col, fn, ylab) in zip(axes, specs):
        vals = [fn(float(plot_df.loc[plot_df["方法"] == m, col].iloc[0])) for m in methods]
        colors = [METHOD_COLORS.get(m, "#94A3B8") for m in methods]
        bars = ax.bar(x, vals, color=colors, edgecolor="#FFF", linewidth=1.5, width=0.72)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("-", "\n") for m in methods], fontsize=8)
        ax.set_ylabel(ylab, fontweight="600")
        ax.set_title(ylab.split("(")[0], fontweight="bold")
        ax.grid(axis="y", color=GRID)
        if col == "消纳提升(pp)":
            ax.axhline(0, color="#64748B", lw=1)
        for b, v in zip(bars, vals):
            fmt = f"{v:.2f}" if col == "消纳提升(pp)" else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() / 2, v, fmt, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8, fontweight="bold")
    fig.tight_layout()
    _save(fig, "01_master_comparison_bars.png")


def _exclude_local_flex(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["方法"] != "Local-Flex"].copy()


def plot_improvement_bars(master: pd.DataFrame):
    _setup()
    df = _with_peak_mw(_exclude_local_flex(master))
    sub = df[df["方法"] != "Baseline"].copy()
    panels = [
        ("碳减排(%)", "碳减排 (%)\n相对 Baseline", "#059669"),
        ("峰值削减(MW)", "峰值削减 (MW)\n相对 Baseline", "#7C3AED"),
        ("消纳提升(pp)", "消纳提升 (pp)\nStorage vs Baseline / Joint vs Carbon-Aware", "#0891B2"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    fig.suptitle("消融对比：算力层 / 储能层 / 联合协同", fontsize=15, fontweight="bold", y=1.02)
    y = np.arange(len(sub))
    for ax, (col, title, color) in zip(axes, panels):
        vals = sub[col].astype(float).values
        bars = ax.barh(y, vals, color=color, edgecolor="white", height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["方法"], fontsize=9)
        ax.axvline(0, color="#64748B", lw=1)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.grid(axis="x", color=GRID)
        for b, v, name in zip(bars, vals, sub["方法"]):
            ha = "left" if v >= 0 else "right"
            offset = 0.3 if v >= 0 else -0.3
            fw = "bold" if name == "Joint-Proposed" else "normal"
            fmt = f"{v:.2f}" if col == "消纳提升(pp)" else f"{v:.1f}"
            ax.text(v + offset, b.get_y() + b.get_height() / 2, fmt,
                    va="center", ha=ha, fontsize=8, fontweight=fw)
    fig.tight_layout()
    _save(fig, "02_improvement_vs_baseline.png")


def plot_radar(master: pd.DataFrame):
    _setup()
    pick = ["Carbon-Aware", "Storage-Only", "Balanced-Joint", "Joint-Proposed"]
    df = _with_peak_mw(master).set_index("方法").loc[pick]
    raw = pd.DataFrame({
        "碳减排": df["碳减排(%)"],
        "峰值削减": df["峰值削减(MW)"],
        "消纳提升": df["消纳提升(pp)"],
        "任务迁移": df["迁移次数"].map(_migration_score),
        "RE利用率": df["新能源利用率(%)"],
    })
    norm = pd.DataFrame(index=raw.index)
    norm["碳减排"] = _norm_col(raw["碳减排"])
    norm["峰值削减"] = _norm_col(raw["峰值削减"])
    norm["消纳提升"] = _norm_col(raw["消纳提升"])
    norm["任务迁移"] = raw["任务迁移"]
    norm["RE利用率"] = _norm_col(raw["RE利用率"])

    labels = list(norm.columns)
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_closed = angles.tolist() + [angles[0]]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for m in pick:
        v = norm.loc[m].tolist() + [norm.loc[m].tolist()[0]]
        c = METHOD_COLORS.get(m, "#64748B")
        lw = 3 if m == "Joint-Proposed" else 1.8
        ax.plot(angles_closed, v, label=m, color=c, lw=lw, marker="o",
                ms=5 if m == "Joint-Proposed" else 3)
        if m == "Joint-Proposed":
            ax.fill(angles_closed, v, alpha=0.12, color=c)

    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="#64748B")
    ax.set_rlabel_position(225)
    ax.set_xticks(angles)
    ax.set_xticklabels([])

    label_r = 1.28
    for ang, label in zip(angles, labels):
        deg = np.degrees(ang)
        if 45 < deg < 135:
            ha, va = "left", "center"
        elif 135 <= deg <= 225:
            ha, va = "center", "top"
        elif 225 < deg < 315:
            ha, va = "right", "center"
        else:
            ha, va = "center", "bottom"
        ax.text(ang, label_r, label, ha=ha, va=va, fontsize=12, fontweight="600", color=TEXT)

    ax.grid(color=GRID, linewidth=0.8)
    ax.set_title("代表方法五维雷达（列内归一化，外圈更优）", fontweight="bold", pad=24, y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.10), facecolor=BG, fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.78, top=0.88, bottom=0.06)
    _save(fig, "03_radar_five_methods.png")


def plot_migration(master: pd.DataFrame):
    _setup()
    plot_df = _exclude_local_flex(master)
    fig, ax = plt.subplots(figsize=(10, 5))
    m = plot_df.set_index("方法")["迁移次数"].astype(int)
    colors = ["#0891B2" if k == "Joint-Proposed" else ("#60A5FA" if v > 0 else "#CBD5E1") for k, v in m.items()]
    bars = ax.bar(m.index, m.values, color=colors, edgecolor="white")
    ax.axhline(150, color="#DC2626", ls="--", lw=1.5, label="上限 150")
    ax.set_ylabel("迁移次数")
    ax.set_title("跨区任务迁移次数", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.legend()
    ax.grid(axis="y", color=GRID)
    for b, v in zip(bars, m.values):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v, str(int(v)), ha="center", va="bottom", fontweight="bold")
    fig.tight_layout()
    _save(fig, "04_migration_counts.png")


def plot_heatmap(master: pd.DataFrame):
    _setup()
    df = _with_peak_mw(_exclude_local_flex(master))
    sub = df[df["方法"] != "Baseline"].copy()
    cols = ["碳减排(%)", "峰值削减(MW)", "消纳提升(pp)"]
    col_labels = ["碳减排\n(%)", "峰值削减\n(MW)", "消纳提升\n(pp)"]
    raw = sub.set_index("方法")[cols].astype(float)
    norm = pd.DataFrame(index=raw.index, columns=cols, dtype=float)
    for c in cols:
        v = raw[c]
        lo, hi = float(v.min()), float(v.max())
        norm[c] = 0.5 if hi - lo < 1e-12 else (v - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    cmap = LinearSegmentedColormap.from_list("heat", ["#EFF6FF", "#0369A1"])
    im = ax.imshow(norm.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(len(raw)))
    ax.set_yticklabels(raw.index, fontsize=9)
    for i, method in enumerate(raw.index):
        for j, c in enumerate(cols):
            val = float(raw.iloc[i, j])
            txt = f"{val:.2f}" if c == "消纳提升(pp)" else f"{val:.1f}"
            color = "white" if norm.iloc[i, j] > 0.55 else "#1E293B"
            fw = "bold" if method == "Joint-Proposed" else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontweight=fw, fontsize=10)
    cbar = plt.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("列内相对水平 (0→1)", fontsize=9)
    ax.set_title("改善指标热力图（每列独立归一化，格内为原始值）", fontweight="bold", pad=10)
    fig.tight_layout()
    _save(fig, "05_improvement_heatmap.png")


def plot_hourly():
    pb, pp = RES_DIR / "hourly_baseline_method.csv", RES_DIR / "hourly_proposed_method.csv"
    if not pb.exists() or not pp.exists():
        return
    _setup()
    hb = pd.read_csv(pb).groupby("Hour")["NetGridImport_MW"].sum().loc[2280:2399]
    hp = pd.read_csv(pp).groupby("Hour")["NetGridImport_MW"].sum().loc[2280:2399]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(hb.index, hb, color="#94A3B8", lw=2.2, label="Baseline")
    ax.plot(hp.index, hp, color="#0891B2", lw=2.5, label="Joint-Proposed")
    ax.fill_between(hb.index, hb, alpha=0.15, color="#94A3B8")
    ax.fill_between(hp.index, hp, alpha=0.15, color="#0891B2")
    ax.set_ylabel("系统净购电 (MW)")
    ax.set_title("末120h 系统净购电对比", fontweight="bold")
    ax.legend(facecolor=BG)
    ax.grid(color=GRID)
    fig.tight_layout()
    _save(fig, "06_hourly_netimport.png")


def plot_regional_peak():
    pb, pp = RES_DIR / "hourly_baseline_method.csv", RES_DIR / "hourly_proposed_method.csv"
    if not pb.exists() or not pp.exists():
        return
    _setup()
    hb = pd.read_csv(pb).groupby("Region")["NetGridImport_MW"].max()
    hp = pd.read_csv(pp).groupby("Region")["NetGridImport_MW"].max()
    x = np.arange(len(REGIONS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - w / 2, [hb.get(r, 0) for r in REGIONS], w, label="Baseline", color="#CBD5E1")
    ax.bar(x + w / 2, [hp.get(r, 0) for r in REGIONS], w, label="Joint-Proposed", color="#0891B2")
    ax.set_xticks(x)
    ax.set_xticklabels([REGION_CN[r] for r in REGIONS])
    ax.set_ylabel("峰值净购 (MW)")
    ax.set_title("各区域峰值净购对比", fontweight="bold")
    ax.legend(facecolor=BG)
    ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    _save(fig, "07_regional_peak.png")


def plot_scenario_figures(scen_tbl: pd.DataFrame):
    """场景敏感性：碳/电价 + 新能源 + 雷达."""
    _setup()
    ref = scen_tbl[scen_tbl["场景标签"] == "参考"]
    if ref.empty:
        return

    # 图8：碳约束 & 电价（非参考场景中的子集）
    sub8 = scen_tbl[scen_tbl["场景标签"].isin([
        "参考", "碳约束-宽松", "碳约束-严格", "电价-均价", "电价-碳联动",
    ])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Joint-Proposed · 碳约束与电价机制敏感性", fontsize=14, fontweight="bold")
    x = np.arange(len(sub8))
    for ax, col, ylab, color in zip(
        axes,
        ["碳排放(tCO2)", "区域峰值净购(MW)"],
        ["碳排放 (tCO2)", "区域峰值净购 (MW)"],
        ["#059669", "#7C3AED"],
    ):
        vals = sub8[col].astype(float).values
        bars = ax.bar(x, vals, color=color, alpha=0.85, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(sub8["场景标签"], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(ylab, fontweight="600")
        ax.grid(axis="y", color=GRID)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    _save(fig, "08_scenario_carbon_pricing.png")

    # 图9：新能源场景
    sub9 = scen_tbl[scen_tbl["场景标签"].isin(["参考", "新能源-高波动", "新能源-低供给"])].copy()
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(sub9))
    w = 0.25
    ax1.bar(x - w, sub9["碳排放(tCO2)"], w, label="碳排放(tCO2)", color="#059669")
    ax1.bar(x, sub9["区域峰值净购(MW)"], w, label="峰值净购(MW)", color="#7C3AED")
    ax1.bar(x + w, sub9["新能源利用率"], w, label="RE利用率(%)", color="#0891B2")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub9["场景标签"], fontsize=10)
    ax1.set_title("Joint-Proposed · 新能源波动场景", fontweight="bold")
    ax1.legend(facecolor=BG)
    ax1.grid(axis="y", color=GRID)
    fig.tight_layout()
    _save(fig, "09_scenario_renewable.png")

    # 图10：场景雷达（列内归一化）
    pick = scen_tbl[scen_tbl["场景标签"].isin(["参考", "新能源-高波动", "新能源-低供给", "碳约束-严格"])].copy()
    if len(pick) < 3:
        return
    raw = pick.set_index("场景标签")[[
        "碳排放(tCO2)", "区域峰值净购(MW)", "新能源利用率", "QoS惩罚", "迁移次数",
    ]].astype(float)
    norm = pd.DataFrame(index=raw.index)
    norm["低碳排"] = _norm_col(raw["碳排放(tCO2)"], lower_better=True)
    norm["低峰值"] = _norm_col(raw["区域峰值净购(MW)"], lower_better=True)
    norm["RE利用"] = _norm_col(raw["新能源利用率"])
    norm["低QoS罚"] = _norm_col(raw["QoS惩罚"], lower_better=True)
    norm["迁移"] = _norm_col(raw["迁移次数"])
    labels = list(norm.columns)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles_closed = angles.tolist() + [angles[0]]
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    colors = ["#0891B2", "#F59E0B", "#DC2626", "#7C3AED"]
    for i, (name, row) in enumerate(norm.iterrows()):
        v = row.tolist() + [row.tolist()[0]]
        c = colors[i % len(colors)]
        ax.plot(angles_closed, v, label=name, color=c, lw=2, marker="o")
    ax.set_ylim(0, 1)
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    for ang, label in zip(angles, labels):
        ax.text(ang, 1.22, label, ha="center", va="center", fontsize=11, fontweight="600")
    ax.set_title("关键场景五维对比（列内归一化）", fontweight="bold", pad=20)
    ax.legend(bbox_to_anchor=(1.2, 1.05), facecolor=BG, fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.78)
    _save(fig, "10_scenario_radar.png")


def plot_all_viz(master: pd.DataFrame):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_master_bars(master)
    plot_improvement_bars(master)
    plot_radar(master)
    plot_migration(master)
    plot_heatmap(master)
    plot_hourly()
    plot_regional_peak()


def plot_all(df=None, moead_path=None):
    p = RES_DIR / "comparison_master_table.csv"
    if p.exists():
        plot_all_viz(pd.read_csv(p))
    else:
        print("[viz] 缺少 comparison_master_table.csv，请先运行 --compare")
