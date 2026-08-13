# -*- coding: utf-8 -*-
"""问题4 · 三类场景主轴可视化（碳约束 / 电价 / 新能源）."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

from config import FIG_DIR, FIG_DPI, RES_DIR

BG = "#FFFFFF"
GRID = "#E8ECF1"
TEXT = "#1E293B"

C_REF = "#0891B2"
C_LOOSE = "#2DD4BF"
C_STRICT = "#059669"
C_FLAT = "#D97706"
C_CARBON = "#7C3AED"
C_HVOL = "#DC2626"
C_LOW = "#E11D48"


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


def _load() -> pd.DataFrame:
    p = RES_DIR / "scenario_proposed_metrics.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}，请先运行 python main.py q4 --fast")
    df = pd.read_csv(p)
    df["re_pct"] = df["renewable_utilization"] * 100
    df["carbon_pct_vs_ref"] = (
        (df["total_carbon_tCO2"] - df.loc[df["场景标签"] == "参考", "total_carbon_tCO2"].iloc[0])
        / df.loc[df["场景标签"] == "参考", "total_carbon_tCO2"].iloc[0] * 100
    )
    ref_peak = float(df.loc[df["场景标签"] == "参考", "peak_regional_net_import_MW"].iloc[0])
    df["peak_ratio_vs_ref"] = df["peak_regional_net_import_MW"] / ref_peak
    return df


def _axis_arrow(ax, x0, y0, x1, y1, label, color="#64748B", fontsize=10):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=14),
    )
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    ax.text(mx, my, label, fontsize=fontsize, color=color, fontweight="600",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=color, alpha=0.92))


def plot_three_axes_overview(df: pd.DataFrame):
    """图11 · 三类场景主轴总览（1×3）."""
    _setup()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("三类外部场景 · 策略主轴与运行结果", fontsize=15, fontweight="bold", y=1.02)

    # ── A. 碳约束：碳排 vs RE消纳 ──
    ax = axes[0]
    sub = df[df["场景标签"].isin(["参考", "碳约束-宽松", "碳约束-严格"])]
    colors = [C_REF, C_LOOSE, C_STRICT]
    labels = ["参考\n(Medium)", "宽松\n(Loose)", "严格\n(Strict)"]
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.scatter(r["re_pct"], r["total_carbon_tCO2"] / 1000, s=180, c=colors[i],
                   edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(labels[i], (r["re_pct"], r["total_carbon_tCO2"] / 1000),
                    textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="600")
    ref = sub[sub["场景标签"] == "参考"].iloc[0]
    strict = sub[sub["场景标签"] == "碳约束-严格"].iloc[0]
    ax.plot([ref["re_pct"], strict["re_pct"]], [ref["total_carbon_tCO2"] / 1000, strict["total_carbon_tCO2"] / 1000],
            "--", color=C_STRICT, alpha=0.5, lw=1.5)
    pct = (strict["total_carbon_tCO2"] - ref["total_carbon_tCO2"]) / ref["total_carbon_tCO2"] * 100
    ax.text(68.5, 26.5, f"严格约束\n碳排 {pct:.0f}%", fontsize=9, color=C_STRICT, fontweight="bold")
    _axis_arrow(ax, 66.5, 31.5, 69.5, 22.5, "Carbon_First\n(碳排↓ RE↑)", C_STRICT)
    ax.set_xlabel("新能源利用率 (%)", fontweight="600")
    ax.set_ylabel("碳排放 (x1000 tCO2)", fontweight="600")
    ax.set_title("主轴1：碳排 vs RE消纳\n（碳约束场景）", fontweight="bold", fontsize=12)
    ax.grid(color=GRID, alpha=0.8)
    ax.set_xlim(64, 71)
    ax.set_ylim(20, 32)

    # ── B. 电价：峰值(套利) vs 碳排(碳信号) ──
    ax = axes[1]
    sub = df[df["场景标签"].isin(["参考", "电价-均价", "电价-碳联动"])]
    colors = [C_REF, C_FLAT, C_CARBON]
    labels = ["TOU\n参考", "均价\nFlat", "碳联动\nCarbon"]
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.scatter(r["peak_regional_net_import_MW"], r["total_carbon_tCO2"] / 1000, s=180, c=colors[i],
                   edgecolors="white", linewidths=1.5, zorder=3)
        mig = int(r["n_migrations"])
        ax.annotate(f"{labels[i]}\n迁移{mig}", (r["peak_regional_net_import_MW"], r["total_carbon_tCO2"] / 1000),
                    textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="600")
    _axis_arrow(ax, 36, 30.5, 44, 33.5, "成本套利↑\n(peak↑)", C_FLAT)
    _axis_arrow(ax, 38, 31.8, 36, 30.5, "碳信号内化\n(CPI本地)", C_CARBON, fontsize=9)
    ax.set_xlabel("区域峰值净购 (MW) — 储能套利能力 proxy", fontweight="600")
    ax.set_ylabel("碳排放 (x1000 tCO2)", fontweight="600")
    ax.set_title("主轴2：成本套利 vs 碳信号\n（电价机制场景）", fontweight="bold", fontsize=12)
    ax.grid(color=GRID, alpha=0.8)

    # ── C. 新能源：迁移(跟踪) vs 峰值 ──
    ax = axes[2]
    sub = df[df["场景标签"].isin(["参考", "新能源-高波动", "新能源-低供给"])]
    colors = [C_REF, C_HVOL, C_LOW]
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.scatter(r["n_migrations"], r["peak_regional_net_import_MW"], s=180, c=colors[i],
                   edgecolors="white", linewidths=1.5, zorder=3)
        tag = r["场景标签"].replace("新能源-", "")
        ax.annotate(f"{tag}\npeak={r['peak_regional_net_import_MW']:.0f}MW",
                    (r["n_migrations"], r["peak_regional_net_import_MW"]),
                    textcoords="offset points", xytext=(0, 12), ha="center", fontsize=9, fontweight="600")
    ref_p = float(ref["peak_regional_net_import_MW"])
    hvol_p = float(sub[sub["场景标签"] == "新能源-高波动"]["peak_regional_net_import_MW"].iloc[0])
    ratio = hvol_p / ref_p
    ax.axhline(ref_p, color=C_REF, ls=":", lw=1.2, alpha=0.7)
    ax.text(135, ref_p + 8, f"参考峰值 {ref_p:.0f} MW", fontsize=8, color=C_REF)
    ax.text(60, 200, f"高波动峰值 ×{ratio:.1f}", fontsize=11, color=C_HVOL, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="#FEE2E2", edgecolor=C_HVOL))
    _axis_arrow(ax, 140, 50, 115, 175, "Peak_Shave\n(时序跟踪)", C_HVOL)
    _axis_arrow(ax, 130, 60, 105, 160, "限迁+本地消纳\n(保守)", C_LOW, fontsize=9)
    ax.set_xlabel("跨区迁移次数 — 时序跟踪力度", fontweight="600")
    ax.set_ylabel("区域峰值净购 (MW)", fontweight="600")
    ax.set_title("主轴3：时序跟踪 vs 本地保守\n（新能源波动场景）", fontweight="bold", fontsize=12)
    ax.grid(color=GRID, alpha=0.8)

    fig.tight_layout()
    _save(fig, "11_three_axes_overview.png")


def plot_carbon_constraint_detail(df: pd.DataFrame):
    """图12 · 碳约束场景：Carbon_First 效果."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("碳约束场景 · 策略切换与碳排变化", fontsize=14, fontweight="bold")

    sub = df[df["场景标签"].isin(["参考", "碳约束-宽松", "碳约束-严格"])].copy()
    sub["order"] = [1, 0, 2]
    sub = sub.sort_values("order")
    x = np.arange(3)
    labels = ["宽松\nLoose", "参考\nMedium", "严格\nStrict"]
    colors = [C_LOOSE, C_REF, C_STRICT]

    ax = axes[0]
    carb = sub["total_carbon_tCO2"].values / 1000
    bars = ax.bar(x, carb, color=colors, edgecolor="white", width=0.55)
    ref_c = carb[1]
    for b, v in zip(bars, carb):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}k", ha="center", fontsize=10, fontweight="600")
    ax.axhline(ref_c, color=C_REF, ls="--", lw=1.2, alpha=0.7)
    strict_pct = (carb[2] - ref_c) / ref_c * 100
    ax.annotate("", xy=(2, carb[2]), xytext=(1, ref_c),
                arrowprops=dict(arrowstyle="-|>", color=C_STRICT, lw=2))
    ax.text(1.5, (carb[2] + ref_c) / 2, f"{strict_pct:.0f}%", fontsize=12, color=C_STRICT, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("碳排放 (x1000 tCO2)", fontweight="600")
    ax.set_title("严格约束 → Carbon_First → 碳排再降 27%", fontweight="bold")
    ax.grid(axis="y", color=GRID)

    ax = axes[1]
    w = 0.35
    ax.bar(x - w / 2, sub["w_carbon"].values, w, label="$w_{carbon}$", color="#059669")
    ax.bar(x + w / 2, sub["w_renewable"].values, w, label="$w_{renewable}$", color="#0891B2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("算力层权重", fontweight="600")
    ax.set_title("策略参数切换：碳权重↑ RE权重↓", fontweight="bold")
    ax.legend(facecolor=BG)
    ax.grid(axis="y", color=GRID)
    ax.set_ylim(0, 0.55)

    fig.tight_layout()
    _save(fig, "12_carbon_constraint_detail.png")


def plot_pricing_detail(df: pd.DataFrame):
    """图13 · 电价机制场景."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("电价机制场景 · 成本套利 vs 碳信号", fontsize=14, fontweight="bold")

    sub = df[df["场景标签"].isin(["参考", "电价-均价", "电价-碳联动"])].copy()
    labels = ["TOU参考", "均价", "碳联动"]
    colors = [C_REF, C_FLAT, C_CARBON]
    x = np.arange(3)

    ax = axes[0]
    metrics = {
        "峰值(MW)": sub["peak_regional_net_import_MW"].values,
        "迁移次数": sub["n_migrations"].values,
    }
    w = 0.35
    ax.bar(x - w / 2, metrics["峰值(MW)"], w, label="峰值净购 (MW)", color="#7C3AED")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, metrics["迁移次数"], w, label="迁移次数", color="#D97706", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("峰值净购 (MW)", fontweight="600", color="#7C3AED")
    ax2.set_ylabel("迁移次数", fontweight="600", color="#D97706")
    ax.set_title("均价→套利失效 peak↑25% | 碳联动→迁移归零", fontweight="bold")
    ax.grid(axis="y", color=GRID, alpha=0.5)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left", facecolor=BG, fontsize=9)

    ax = axes[1]
    params = sub[["w_cost", "w_carbon", "gc_keep", "peak_discharge"]].values
    im = ax.imshow(params.T, aspect="auto", cmap="YlGnBu", vmin=0, vmax=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["$w_{cost}$", "$w_{carbon}$", "$gc_{keep}$", "$peak_{dis}$"])
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{params[j, i]:.2f}", ha="center", va="center", fontsize=10, fontweight="600")
    ax.set_title("策略参数热力图", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    _save(fig, "13_pricing_mechanism_detail.png")


def plot_re_volatility_detail(df: pd.DataFrame):
    """图14 · 新能源波动：峰值恶化 5×+."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("新能源波动场景 · 峰值恶化与策略切换", fontsize=14, fontweight="bold")

    sub = df[df["场景标签"].isin(["参考", "新能源-高波动", "新能源-低供给"])].copy()
    labels = ["参考", "高波动\nσ=28%", "低供给\n-28%"]
    colors = [C_REF, C_HVOL, C_LOW]
    x = np.arange(3)
    peaks = sub["peak_regional_net_import_MW"].values
    ref_peak = peaks[0]

    ax = axes[0]
    bars = ax.bar(x, peaks, color=colors, edgecolor="white", width=0.55)
    ax.axhline(ref_peak, color=C_REF, ls="--", lw=1.5, label=f"参考峰值 {ref_peak:.0f} MW")
    for b, v, ratio in zip(bars, peaks, sub["peak_ratio_vs_ref"].values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}\n(×{ratio:.1f})",
                ha="center", fontsize=10, fontweight="600")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("区域峰值净购 (MW)", fontweight="600")
    ax.set_title("高波动 → 峰值恶化 5× 以上", fontweight="bold")
    ax.legend(facecolor=BG)
    ax.grid(axis="y", color=GRID)

    ax = axes[1]
    qos = sub["qos_penalty"].values
    mig = sub["n_migrations"].values
    ax.bar(x - 0.2, qos, 0.4, label="QoS惩罚", color="#DC2626", alpha=0.85)
    ax2 = ax.twinx()
    ax2.plot(x, mig, "o-", color="#0891B2", lw=2.5, markersize=10, label="迁移次数")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("QoS惩罚", fontweight="600", color="#DC2626")
    ax2.set_ylabel("迁移次数", fontweight="600", color="#0891B2")
    ax.set_title("Peak_Shave vs 限迁+本地消纳", fontweight="bold")
    ax.grid(axis="y", color=GRID, alpha=0.5)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left", facecolor=BG, fontsize=9)

    fig.tight_layout()
    _save(fig, "14_re_volatility_detail.png")


def plot_preset_switching(df: pd.DataFrame):
    """图15 · 策略预设切换决策图."""
    _setup()
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("场景感知 · 策略预设动态切换", fontsize=16, fontweight="bold", pad=16)

    boxes = [
        (5, 9.2, "场景感知模块", "#E2E8F0", TEXT),
        (2, 7.2, "碳约束\nLoose / Medium / Strict", "#D1FAE5", "#065F46"),
        (5, 7.2, "电价机制\nTOU / Flat / Carbon", "#EDE9FE", "#5B21B6"),
        (8, 7.2, "新能源\nBaseline / HighVol / LowRE", "#FEE2E2", "#991B1B"),
        (1.2, 4.8, "RE消纳优先\n$w_{re}$↑ $gc$↓", C_LOOSE, "white"),
        (2.8, 4.8, "Carbon_First\n$w_c$↑↑ 碳排−27%", C_STRICT, "white"),
        (4.6, 4.8, "成本优先\n$w_{cost}$↑ $peak$↓", C_FLAT, "white"),
        (5.8, 4.8, "CPI本地最优\n迁移→0", C_CARBON, "white"),
        (7.6, 4.8, "Peak_Shave\npeak×5.4", C_HVOL, "white"),
        (9.0, 4.8, "限迁+本地消纳\nmig 150→109", C_LOW, "white"),
        (5, 2.2, "上层调度 + 下层储能 LP\n→ 六目标协同输出", C_REF, "white"),
    ]
    for x, y, txt, fc, tc in boxes:
        w, h = (2.2 if y > 7 else 1.5 if y > 4.5 else 3.5), 0.9
        if y == 9.2:
            w = 3.0
        if y == 2.2:
            w, h = 4.5, 1.0
        rect = mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.08",
            facecolor=fc, edgecolor="#CBD5E1", linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x, y, txt, ha="center", va="center", fontsize=9 if y > 4 else 10,
                fontweight="600", color=tc)

    for x0, y0, x1, y1 in [(5, 8.7, 2, 7.7), (5, 8.7, 5, 7.7), (5, 8.7, 8, 7.7),
                            (2, 6.7, 1.2, 5.3), (2, 6.7, 2.8, 5.3),
                            (5, 6.7, 4.6, 5.3), (5, 6.7, 5.8, 5.3),
                            (8, 6.7, 7.6, 5.3), (8, 6.7, 9.0, 5.3)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.5))
    for x in [1.2, 2.8, 4.6, 5.8, 7.6, 9.0]:
        ax.annotate("", xy=(5, 2.8), xytext=(x, 4.3),
                    arrowprops=dict(arrowstyle="-|>", color="#0891B2", lw=1.2, alpha=0.6))

    ax.text(5, 0.5, "核心结论：碳约束严格 → Carbon_First(−27%)  |  新能源高波动 → Peak_Shave(peak×5.4)",
            ha="center", fontsize=11, fontweight="600", color=TEXT,
            bbox=dict(boxstyle="round", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    fig.tight_layout()
    _save(fig, "15_preset_switching_flow.png")


def plot_impact_waterfall(df: pd.DataFrame):
    """图16 · 相对参考的影响幅度."""
    _setup()
    sub = df[df["场景标签"] != "参考"].copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    labels = sub["场景标签"].str.replace("碳约束-", "碳·").str.replace("电价-", "价·").str.replace("新能源-", "RE·")
    x = np.arange(len(labels))

    carb = sub["carbon_pct_vs_ref"].values
    peak = (sub["peak_ratio_vs_ref"].values - 1) * 100

    w = 0.35
    ax.bar(x - w / 2, carb, w, label="碳排变化 (%)", color="#059669")
    ax.bar(x + w / 2, peak, w, label="峰值变化 (%)", color="#7C3AED")
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("相对参考场景变化 (%)", fontweight="600")
    ax.set_title("各场景相对参考的影响幅度", fontweight="bold", fontsize=13)
    ax.legend(facecolor=BG)
    ax.grid(axis="y", color=GRID)

    for i, (c, p) in enumerate(zip(carb, peak)):
        ax.text(i - w / 2, c + (3 if c >= 0 else -8), f"{c:+.0f}%", ha="center", fontsize=8, fontweight="600")
        ax.text(i + w / 2, p + (3 if p >= 0 else -8), f"{p:+.0f}%", ha="center", fontsize=8, fontweight="600")

    fig.tight_layout()
    _save(fig, "16_scenario_impact_waterfall.png")


def plot_all_scenario_axes():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = _load()
    plot_three_axes_overview(df)
    plot_carbon_constraint_detail(df)
    plot_pricing_detail(df)
    plot_re_volatility_detail(df)
    plot_preset_switching(df)
    plot_impact_waterfall(df)
    print("[viz_scenario_axes] 完成 6 张场景主轴图 (11–16)")


if __name__ == "__main__":
    plot_all_scenario_axes()
