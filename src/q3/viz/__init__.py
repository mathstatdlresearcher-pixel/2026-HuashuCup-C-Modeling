# -*- coding: utf-8 -*-
"""问题3 静态可视化 — 高对比 Baseline vs Optimized."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR, FIG_DPI, REGIONS, SETTLEMENT, THEME, REGION_COLORS, METHOD_COLORS, RES_DIR


_STALE_FIGURES = (
    "01_soc_compare.png",
    "02_net_import.png",
    "03_metrics_bar.png",
)
VIZ_DETAIL_HOURS = 48  # 典型窗口长度（便于 Baseline vs Optimized 对比）


def _setup():
    import matplotlib.font_manager as fm

    for fname in ("Microsoft YaHei", "SimHei", "SimSun"):
        if any(fname.lower() in f.name.lower() for f in fm.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [fname, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
    })


def _cleanup_stale_figures() -> None:
    for name in _STALE_FIGURES:
        path = FIG_DIR / name
        if path.exists():
            path.unlink()
            print(f"[viz] removed stale {name}")


def plot_hero_dashboard(h_base: pd.DataFrame, h_opt: pd.DataFrame, cmp: pd.DataFrame, out: Path) -> None:
    """四宫格核心指标 + 改善百分比."""
    _setup()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    metrics = [
        ("total_buy_CNY", "Buy Cost (CNY)", 1e-6, "M CNY"),
        ("total_carbon_tCO2", "Carbon (tCO2)", 1.0, "tCO2"),
        ("peak_net_import_MW", "System Peak Net Import (MW)", 1.0, "MW"),
        ("peak_gp_MW", "Regional Peak Grid Purchase (MW)", 1.0, "MW"),
    ]
    for ax, (key, title, scale, unit) in zip(axes.flat, metrics):
        row = cmp[cmp.Metric == key].iloc[0]
        b, o = float(row["Baseline"]) * scale, float(row["Optimized"]) * scale
        imp = float(row["Improve_pct"])
        bars = ax.bar(["Baseline", "Optimized"], [b, o], color=[THEME["baseline"], THEME["optimized"]], width=0.55)
        ax.set_title(title)
        ax.set_ylabel(unit)
        for bar, val in zip(bars, [b, o]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2g}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.text(0.5, 0.92, f"Improve {imp:.1f}%", transform=ax.transAxes, ha="center",
                fontsize=11, color=THEME["teal"], fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Q3 Storage Optimization — Key Metrics", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_gp_by_region(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """分区购电总量 + 峰值对比（柱状图，差异最明显）."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    b_sum, o_sum, b_peak, o_peak = [], [], [], []
    for r in REGIONS:
        b_sum.append(h_base[h_base.Region == r].GridPurchase_MW.sum())
        o_sum.append(h_opt[h_opt.Region == r].GridPurchase_MW.sum())
        b_peak.append(h_base[h_base.Region == r].GridPurchase_MW.max())
        o_peak.append(h_opt[h_opt.Region == r].GridPurchase_MW.max())

    x = np.arange(len(REGIONS))
    w = 0.35
    for ax, bvals, ovals, title, ylabel in [
        (axes[0], b_sum, o_sum, "Total Grid Purchase by Region", "MWh"),
        (axes[1], b_peak, o_peak, "Peak Grid Purchase by Region", "MW"),
    ]:
        ax.bar(x - w / 2, bvals, w, label="Baseline", color=THEME["baseline"])
        ax.bar(x + w / 2, ovals, w, label="Optimized", color=THEME["optimized"])
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("Region", "R") for r in REGIONS])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _peak_shaving_window(b: pd.DataFrame, half_win: int | None = None) -> tuple[int, int]:
    """以区域 GP 峰值时刻为中心，取 48h 窗口."""
    half = half_win if half_win is not None else VIZ_DETAIL_HOURS // 2
    peak_h = int(b.loc[b.GridPurchase_MW.idxmax(), "Hour"])
    t0 = max(int(b.Hour.min()), peak_h - half)
    t1 = min(int(b.Hour.max()) + 1, peak_h + half)
    return t0, t1


def _best_gc_shift_window(b: pd.DataFrame, o: pd.DataFrame, win: int | None = None, step: int = 12) -> tuple[int, int]:
    """选取 GC 削减最明显的连续 win 小时窗口."""
    win = win or VIZ_DETAIL_HOURS
    m = b[["Hour", "GridCharge_MW"]].merge(
        o[["Hour", "GridCharge_MW"]], on="Hour", suffixes=("_b", "_o"),
    )
    m["dgc"] = m["GridCharge_MW_b"] - m["GridCharge_MW_o"]
    t_max = int(m["Hour"].max())
    best_t0, best_sum = 0, -1.0
    for t0 in range(0, max(t_max - win + 1, 1), step):
        s = float(m[(m.Hour >= t0) & (m.Hour < t0 + win)]["dgc"].sum())
        if s > best_sum:
            best_sum, best_t0 = s, t0
    return best_t0, best_t0 + win


def _paired_compare_ax(ax, hours, b_vals, o_vals, ylabel, title, b_label, o_label, delta_label, *, full_range: bool = False):
    """Baseline vs Optimized 成对对比 + 差异填充."""
    b_vals = np.asarray(b_vals, float)
    o_vals = np.asarray(o_vals, float)
    ax.fill_between(hours, 0, b_vals, alpha=0.35, color=THEME["baseline"], label=b_label, linewidth=0)
    ax.plot(hours, b_vals, color="#64748B", lw=0.9 if full_range else 1.3, ls="--")
    ax.plot(
        hours, o_vals, color=THEME["optimized"],
        lw=1.0 if full_range else 2.2,
        marker=None if full_range else "o",
        ms=2.5 if not full_range else 0,
        label=o_label,
    )
    delta = b_vals - o_vals
    ax.fill_between(hours, o_vals, b_vals, where=delta > 0.5, alpha=0.28, color=THEME["teal"], label=delta_label)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    if full_range:
        ax.set_xlim(0, SETTLEMENT)


def plot_peak_hour_detail(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """RegionD 削峰：48h 典型窗口，GP / 放电 / 网购充电 / SOC 分项对比."""
    _setup()
    region = "RegionD"
    b_full = h_base[h_base.Region == region].sort_values("Hour")
    o_full = h_opt[h_opt.Region == region].sort_values("Hour")
    t0, t1 = _peak_shaving_window(b_full)
    b = b_full[(b_full.Hour >= t0) & (b_full.Hour < t1)]
    o = o_full[(o_full.Hour >= t0) & (o_full.Hour < t1)]
    hours = b.Hour.to_numpy()

    peak_b = float(b.GridPurchase_MW.max())
    peak_o = float(o.GridPurchase_MW.max())
    shave = peak_b - peak_o

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1, 1]})

    ax0 = axes[0]
    ax0.fill_between(hours, 0, b.GridPurchase_MW, alpha=0.40, color=THEME["baseline"], label="Baseline GP", linewidth=0)
    ax0.plot(hours, o.GridPurchase_MW, color=THEME["optimized"], lw=2.0, marker="o", ms=2.5, label="Optimized GP")
    gp_delta = (b.GridPurchase_MW - o.GridPurchase_MW).to_numpy()
    ax0.fill_between(hours, o.GridPurchase_MW, b.GridPurchase_MW, where=gp_delta > 0.5,
                     alpha=0.30, color=THEME["teal"], label="Peak shaved")
    ax0.set_ylabel("Grid Purchase (MW)")
    ax0.set_title(
        f"{region} — Peak Shaving  (h {t0}–{t1}, {VIZ_DETAIL_HOURS}h window)\n"
        f"Peak GP: {peak_b:.1f} → {peak_o:.1f} MW  (shaved {shave:.1f} MW)",
        fontsize=11,
    )
    ax0.legend(loc="upper right", fontsize=9)
    ax0.grid(alpha=0.3)

    _paired_compare_ax(
        axes[1], hours, b.DischargePower_MW, o.DischargePower_MW,
        "Discharge Power (MW)", "Discharge — Baseline vs Optimized",
        "Baseline DP", "Optimized DP", "Extra discharge",
    )
    _paired_compare_ax(
        axes[2], hours, b.GridCharge_MW, o.GridCharge_MW,
        "Grid Charge (MW)", "Grid Charge — Baseline vs Optimized",
        "Baseline GC", "Optimized GC", "GC reduced",
    )

    ax3 = axes[3]
    ax3.plot(hours, b.SOC_MWh, color=THEME["baseline"], lw=1.8, ls="--", label="Baseline SOC")
    ax3.plot(hours, o.SOC_MWh, color=THEME["optimized"], lw=2.0, label="Optimized SOC")
    ax3.fill_between(hours, b.SOC_MWh, o.SOC_MWh, alpha=0.18, color=THEME["teal"])
    ax3.set_ylabel("SOC (MWh)")
    ax3.set_xlabel("Hour")
    ax3.set_title("State of Charge", fontsize=10)
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_soc_compare(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    _setup()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, r in zip(axes.flat, REGIONS):
        b = h_base[h_base.Region == r]
        o = h_opt[h_opt.Region == r]
        ax.plot(b.Hour, b.SOC_MWh, color=THEME["baseline"], lw=1.5, ls="--", label="Baseline")
        ax.plot(o.Hour, o.SOC_MWh, color=THEME["optimized"], lw=1.8, label="Optimized")
        delta = (o.SOC_MWh - b.SOC_MWh).abs().max()
        ax.set_title(f"{r}  max|ΔSOC|={delta:.0f}")
        ax.grid(alpha=0.3)
        ax.set_ylabel("SOC (MWh)")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Hour")
    fig.suptitle("SOC Trajectory Comparison", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_system_gp_timeseries(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """全系统逐时网购之和 — 直观展示削峰效果."""
    _setup()
    b_sys = h_base.groupby("Hour")["GridPurchase_MW"].sum()
    o_sys = h_opt.groupby("Hour")["GridPurchase_MW"].sum()

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.fill_between(b_sys.index, 0, b_sys.values, alpha=0.35, color=THEME["baseline"], label="Baseline (system GP)")
    ax.plot(o_sys.index, o_sys.values, color=THEME["optimized"], lw=1.2, label="Optimized (system GP)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Sum GridPurchase (MW)")
    ax.set_title("System-Wide Hourly Grid Purchase — Baseline vs Optimized")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 2400)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_gc_rc_shift(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """RegionD：GC→RC 策略对比 — 48h 典型窗口."""
    _setup()
    region = "RegionD"
    b_full = h_base[h_base.Region == region].sort_values("Hour")
    o_full = h_opt[h_opt.Region == region].sort_values("Hour")
    t0, t1 = _best_gc_shift_window(b_full, o_full)
    b = b_full[(b_full.Hour >= t0) & (b_full.Hour < t1)]
    o = o_full[(o_full.Hour >= t0) & (o_full.Hour < t1)]
    hours = b.Hour.to_numpy()

    gc_saved = float((b.GridCharge_MW - o.GridCharge_MW).clip(lower=0).sum())
    rc_gain = float((o.RenewableCharge_MW - b.RenewableCharge_MW).clip(lower=0).sum())

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})

    ax0 = axes[0]
    ax0.fill_between(hours, 0, b.GridCharge_MW, alpha=0.40, color=THEME["baseline"], label="Baseline GC", linewidth=0)
    ax0.plot(hours, b.GridCharge_MW, color="#64748B", lw=1.2)
    ax0.plot(hours, o.GridCharge_MW, color=THEME["optimized"], lw=2.0, marker="o", ms=2.5, label="Optimized GC")
    delta_gc = (b.GridCharge_MW - o.GridCharge_MW).to_numpy()
    ax0.fill_between(hours, o.GridCharge_MW, b.GridCharge_MW, where=delta_gc > 0.5,
                     alpha=0.30, color=THEME["teal"], label="GC reduced")
    ax0.set_ylabel("Grid Charge (MW)")
    ax0.set_title(
        f"{region} — GridCharge → RenewableCharge  (h {t0}–{t1}, {VIZ_DETAIL_HOURS}h window)\n"
        f"GC saved {gc_saved:.0f} MWh  |  RC gained {rc_gain:.0f} MWh in window",
        fontsize=11,
    )
    ax0.legend(loc="upper right", ncol=3, fontsize=9)
    ax0.grid(alpha=0.3)

    ax1 = axes[1]
    ax1.fill_between(hours, 0, b.RenewableCharge_MW, alpha=0.35, color="#94A3B8", label="Baseline RC", linewidth=0)
    ax1.plot(hours, b.RenewableCharge_MW, color="#64748B", lw=1.2, ls="--")
    ax1.plot(hours, o.RenewableCharge_MW, color=THEME["optimized"], lw=2.0, marker="o", ms=2.5, label="Optimized RC")
    delta_rc = (o.RenewableCharge_MW - b.RenewableCharge_MW).to_numpy()
    ax1.fill_between(hours, b.RenewableCharge_MW, o.RenewableCharge_MW, where=delta_rc > 0.5,
                     alpha=0.30, color=THEME["amber"], label="RC increased")
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Renewable Charge (MW)")
    ax1.legend(loc="upper right", ncol=3, fontsize=9)
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_gp_reduction_delta(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """逐时网购削减量 = Baseline GP - Optimized GP（差异最直观）."""
    _setup()
    b_sys = h_base.groupby("Hour")["GridPurchase_MW"].sum()
    o_sys = h_opt.groupby("Hour")["GridPurchase_MW"].sum()
    delta = b_sys - o_sys
    hours = delta.index.to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax0 = axes[0]
    ax0.fill_between(hours, 0, b_sys.values, alpha=0.35, color=THEME["baseline"], label="Baseline GP")
    ax0.plot(hours, o_sys.values, color=THEME["optimized"], lw=1.4, label="Optimized GP")
    ax0.set_ylabel("System Grid Purchase (MW)")
    ax0.set_title("System Hourly Grid Purchase — Baseline vs Optimized")
    ax0.legend(loc="upper right")
    ax0.grid(alpha=0.3)
    ax0.set_xlim(0, 2400)

    ax1 = axes[1]
    ax1.fill_between(hours, 0, delta.values, color=THEME["teal"], alpha=0.75, label="GP reduction")
    ax1.axhline(0, color="#64748B", lw=0.8)
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("Delta GP (MW)")
    ax1.set_title(f"Hourly GP Reduction (total {delta.sum():.0f} MWh saved)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_net_import_by_region(h_base: pd.DataFrame, h_opt: pd.DataFrame, out: Path) -> None:
    """分区峰值网购对比（柱状图，避免 6 条时序叠在一起看不出差异）."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(REGIONS))
    w = 0.35

    b_peak = [h_base[h_base.Region == r].GridPurchase_MW.max() for r in REGIONS]
    o_peak = [h_opt[h_opt.Region == r].GridPurchase_MW.max() for r in REGIONS]
    b_sum = [h_base[h_base.Region == r].GridPurchase_MW.sum() for r in REGIONS]
    o_sum = [h_opt[h_opt.Region == r].GridPurchase_MW.sum() for r in REGIONS]

    for ax, bvals, ovals, title, ylabel in [
        (axes[0], b_peak, o_peak, "Peak Grid Purchase by Region", "MW"),
        (axes[1], b_sum, o_sum, "Total Grid Purchase by Region", "MWh"),
    ]:
        ax.bar(x - w / 2, bvals, w, label="Baseline", color=THEME["baseline"])
        ax.bar(x + w / 2, ovals, w, label="Optimized", color=THEME["optimized"])
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("Region", "R") for r in REGIONS])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        for i, (bv, ov) in enumerate(zip(bvals, ovals)):
            if bv > 1e-6:
                pct = (bv - ov) / bv * 100
                ax.text(i, max(bv, ov) * 1.02, f"-{pct:.0f}%", ha="center", fontsize=8, color=THEME["teal"])

    fig.suptitle("Per-Region Grid Purchase — Clear Baseline vs Optimized Bars", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_improvement_pct(cmp: pd.DataFrame, out: Path) -> None:
    _setup()
    show = cmp[cmp.Metric.isin([
        "total_buy_CNY", "total_carbon_tCO2", "peak_gp_MW", "peak_net_import_MW",
        "peak_system_gp_MW", "system_std_net_import_MW",
    ])].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [THEME["teal"] if v > 0 else THEME["rose"] for v in show["Improve_pct"]]
    bars = ax.barh(show["Metric_CN"], show["Improve_pct"], color=colors)
    ax.axvline(0, color="#64748B", lw=0.8)
    ax.set_xlabel("Improvement (%)")
    ax.set_title("Optimized vs Baseline — Improvement by Metric")
    for bar, val in zip(bars, show["Improve_pct"]):
        ax.text(val + (1 if val >= 0 else -1), bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _method_improvement(summary: pd.DataFrame, method: str, metric: str) -> float:
    """相对 Baseline 改善率（%，越低越好的指标）."""
    base = summary[summary.Method == "Baseline"].iloc[0]
    row = summary[summary.Method == method].iloc[0]
    bv, mv = float(base[metric]), float(row[metric])
    return (bv - mv) / bv * 100 if bv else 0.0


def plot_methods_comparison(summary: pd.DataFrame, out: Path) -> None:
    """左：绝对值（柱越矮越好）；右：相对 Baseline 降低幅度（越高越好）."""
    _setup()
    metric_specs = [
        ("total_buy_CNY", "购电费用", "M CNY", 1e-6),
        ("total_carbon_tCO2", "碳排放", "ktCO2", 1e-3),
        ("peak_gp_MW", "单区峰值网购", "MW", 1.0),
        ("peak_net_import_MW", "系统峰值净购电", "MW", 1.0),
    ]
    plot_methods = [m for m in summary.Method if m != "Baseline"]
    base = summary[summary.Method == "Baseline"].iloc[0]

    x = np.arange(len(metric_specs))
    n = len(plot_methods)
    w = min(0.14, 0.72 / max(n, 1))
    offsets = np.linspace(-(n - 1) / 2 * w, (n - 1) / 2 * w, n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.55, 1]})

    # —— 左图：绝对值，越低越好 ——
    ax0 = axes[0]
    for i, mname in enumerate(plot_methods):
        row = summary[summary.Method == mname].iloc[0]
        vals = [float(row[k]) * sc for k, _, _, sc in metric_specs]
        bars = ax0.bar(
            x + offsets[i], vals, w, label=mname,
            color=METHOD_COLORS.get(mname, THEME["baseline"]),
            edgecolor="#0891B2" if mname == "Proposed" else "white",
            linewidth=1.6 if mname == "Proposed" else 0.3,
        )
        if mname == "Proposed":
            for j, (bar, (k, _, _, sc)) in enumerate(zip(bars, metric_specs)):
                bv = float(base[k]) * sc
                if float(row[k]) * sc <= float(summary[summary.Method != "Baseline"][k].min()) * sc + 1e-9:
                    ax0.text(
                        bar.get_x() + bar.get_width() / 2, bar.get_height() + bv * 0.02,
                        "最低", ha="center", va="bottom", fontsize=6.5, color="#0891B2", fontweight="bold",
                    )

    for j, (k, cn, unit, sc) in enumerate(metric_specs):
        ax0.axhline(float(base[k]) * sc, xmin=(j - 0.38) / len(metric_specs), xmax=(j + 0.38) / len(metric_specs),
                    color=THEME["muted"], ls="--", lw=1.0, zorder=0)
        ax0.text(j, float(base[k]) * sc, " Baseline", fontsize=7, color=THEME["muted"], va="bottom")

    ax0.set_xticks(x)
    ax0.set_xticklabels([f"{cn}\n({unit})" for _, cn, unit, _ in metric_specs], fontsize=8.5)
    ax0.set_ylabel("绝对值（柱越矮 = 越优）")
    ax0.set_title("绝对指标对比：Proposed 应为最低柱（非最高）")
    ax0.set_ylim(bottom=0)
    ax0.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax0.grid(axis="y", alpha=0.3)

    # —— 右图：降低幅度 %，越高越好 ——
    ax1 = axes[1]
    for i, mname in enumerate(plot_methods):
        imps = [_method_improvement(summary, mname, k) for k, _, _, _ in metric_specs]
        colors = [METHOD_COLORS.get(mname, THEME["baseline"]) if v >= 0 else "#FCA5A5" for v in imps]
        ax1.bar(
            x + offsets[i], imps, w, label=mname, color=colors,
            edgecolor="#0891B2" if mname == "Proposed" else "white",
            linewidth=1.6 if mname == "Proposed" else 0.3,
        )

    ax1.axhline(0, color=THEME["muted"], lw=0.8, ls="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([cn for _, cn, _, _ in metric_specs], fontsize=9)
    ax1.set_ylabel("相对 Baseline 降低幅度 (%)  ↑越高越好")
    ax1.set_title("降低幅度：Proposed 柱最高 = 降得最多")
    ax1.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    fig.text(0.5, 0.01,
             "说明：购电费/峰值网购本身越低越好；右图“降低幅度”越高代表相对 Baseline 改善越大，并非绝对值越高越好。",
             ha="center", fontsize=8, color=THEME["muted"])

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_methods_radar(summary: pd.DataFrame, out: Path) -> None:
    """剩余占比折线：相对 Baseline 的剩余水平(%)，越低越好，Proposed 应最低."""
    _setup()
    metric_specs = [
        ("total_buy_CNY", "购电费用"),
        ("total_carbon_tCO2", "碳排放"),
        ("peak_gp_MW", "峰值网购"),
        ("peak_net_import_MW", "峰值净购电"),
    ]
    x_labels = [m[1] for m in metric_specs]
    x = np.arange(len(x_labels))
    base = summary[summary.Method == "Baseline"].iloc[0]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    plot_order = [m for m in summary.Method if m not in ("Baseline", "Proposed")] + ["Proposed"]

    for mname in plot_order:
        row = summary[summary.Method == mname].iloc[0]
        remain = [float(row[k]) / float(base[k]) * 100 if float(base[k]) else 100 for k, _ in metric_specs]
        lw = 2.6 if mname == "Proposed" else 1.4
        ms = 9 if mname == "Proposed" else 6
        ax.plot(
            x, remain, "o-", lw=lw, ms=ms, label=mname,
            color=METHOD_COLORS.get(mname, THEME["baseline"]),
            zorder=5 if mname == "Proposed" else 3,
        )

    ax.axhline(100, color=THEME["muted"], lw=1.0, ls="--", label="Baseline (=100%)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("相对 Baseline 剩余水平 (%)  ↓越低越好")
    ax.set_title("各算法相对 Baseline 的剩余负担（Proposed 线应最低）")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    y_vals = [
        float(summary[summary.Method == m].iloc[0][k]) / float(base[k]) * 100
        for m in plot_order for k, _ in metric_specs
    ]
    ax.set_ylim(max(0, min(y_vals) - 8), min(115, max(y_vals) + 8))

    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_methods_master_table(master: pd.DataFrame, out: Path) -> None:
    """大表格图（论文用）."""
    _setup()
    display_cols = [
        "算法", "类型", "购电费用_亿元", "碳排放_万吨",
        "单区峰值网购_MW", "系统峰值净购电_MW",
        "购电改善_%", "碳排改善_%", "峰值网购改善_%", "净购电峰值改善_%",
        "核心指标全面最优",
    ]
    df = master[display_cols].copy()
    for c in df.columns:
        if c in ("算法", "类型", "核心指标全面最优"):
            continue
        df[c] = df[c].apply(lambda v: "—" if pd.isna(v) else f"{float(v):.2f}")

    fig_h = 0.45 * (len(df) + 2)
    fig, ax = plt.subplots(figsize=(16, max(fig_h, 4.5)))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.45)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#E2E8F0")
            cell.set_text_props(fontweight="bold")
        elif r > 0 and df.iloc[r - 1]["算法"] == "Proposed":
            cell.set_facecolor("#ECFEFF")
        elif r > 0 and df.iloc[r - 1]["算法"] == "Baseline":
            cell.set_facecolor("#F8FAFC")

    ax.set_title("问题3 · 多算法对比总表", fontsize=13, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_all(h_base: pd.DataFrame, h_opt: pd.DataFrame, cmp: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_figures()
    plot_hero_dashboard(h_base, h_opt, cmp, FIG_DIR / "01_hero_dashboard.png")
    plot_gp_by_region(h_base, h_opt, FIG_DIR / "02_gp_by_region.png")
    plot_gp_reduction_delta(h_base, h_opt, FIG_DIR / "03_gp_reduction_delta.png")
    plot_peak_hour_detail(h_base, h_opt, FIG_DIR / "04_peak_shaving_RegionD.png")
    plot_gc_rc_shift(h_base, h_opt, FIG_DIR / "05_gc_to_rc_RegionD.png")
    plot_soc_compare(h_base, h_opt, FIG_DIR / "06_soc_compare.png")
    plot_improvement_pct(cmp, FIG_DIR / "07_improvement_pct.png")
    plot_net_import_by_region(h_base, h_opt, FIG_DIR / "08_region_gp_bars.png")
    methods_path = RES_DIR / "methods_summary.csv"
    if methods_path.exists():
        summary = pd.read_csv(methods_path)
        plot_methods_comparison(summary, FIG_DIR / "09_methods_comparison.png")
        plot_methods_radar(summary, FIG_DIR / "10_methods_radar.png")
        master_path = RES_DIR / "methods_master_table.csv"
        if master_path.exists():
            plot_methods_master_table(pd.read_csv(master_path), FIG_DIR / "11_methods_master_table.png")
        else:
            from eval.compare import build_master_table
            plot_methods_master_table(build_master_table(summary), FIG_DIR / "11_methods_master_table.png")
    old_ts = FIG_DIR / "03_system_gp_timeseries.png"
    if old_ts.exists():
        old_ts.unlink()
    n = 12 if methods_path.exists() and (RES_DIR / "strategy_system_impact.csv").exists() else (
        11 if methods_path.exists() else 8
    )
    print(f"[viz] {n} figures saved → {FIG_DIR}")
