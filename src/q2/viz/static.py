# -*- coding: utf-8 -*-
"""Matplotlib 静态图 — 360dpi · 白底."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import (
    CLOSURE_END,
    CLOSURE_START,
    COST_SCALE,
    FIG_DIR,
    FIG_DPI,
    GANTT_END,
    GANTT_START,
    MAIN_END,
    REGION_CN,
    REGION_COLORS,
    REGIONS,
    SETTLEMENT,
    TASK_CN,
    TASK_COLORS,
    TASK_TYPES,
    THEME,
)


def _style():
    mpl.rcParams.update(
        {
            "figure.facecolor": THEME["bg"],
            "axes.facecolor": THEME["panel"],
            "savefig.facecolor": THEME["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": THEME["text"],
            "text.color": THEME["text"],
            "xtick.color": THEME["muted"],
            "ytick.color": THEME["muted"],
            "grid.color": THEME["grid"],
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial"],
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )


def _save(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor=THEME["bg"], edgecolor="none")
    plt.close(fig)
    print(f"  [fig] {path.name} ({FIG_DPI}dpi)")
    return path


def plot_hero_dashboard(base_m: Dict, carb_m: Dict, hourly_c: pd.DataFrame):
    _style()
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 4, hspace=0.42, wspace=0.35, height_ratios=[0.85, 1.1, 1.1])

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(0.5, 0.72, "问题2 · 碳感知算电协同调度 · 精英版", ha="center", fontsize=20, fontweight="bold", color=THEME["blue"])
    ax_title.text(0.5, 0.38, "TOPSIS多准则决策 × 边际能量归因 × 跨区迁移优化", ha="center", fontsize=12, color=THEME["muted"])

    cards = [
        ("售电收益提升", f'{(carb_m["AI_attr_sell_CNY"]-base_m["AI_attr_sell_CNY"])/1e8:.2f}×10⁸', THEME["teal"]),
        ("AI碳减排", f'{(base_m["AI_attr_carbon_tCO2"]-carb_m["AI_attr_carbon_tCO2"]):.1f} tCO2', THEME["rose"]),
        ("新能源利用率", f'{carb_m["renewable_utilization"]*100:.2f}%', THEME["blue"]),
        ("迁移任务", f'{carb_m.get("n_migrations",0)} 次', THEME["amber"]),
        ("平均时延", f'{carb_m["mean_latency_ms"]:.2f} ms', THEME["violet"]),
    ]
    for i, (t, v, c) in enumerate(cards):
        x = 0.04 + i * 0.19
        ax_title.add_patch(
            FancyBboxPatch(
                (x, 0.05), 0.17, 0.22,
                boxstyle="round,pad=0.01",
                transform=ax_title.transAxes,
                facecolor=THEME["card"],
                edgecolor=c,
                lw=2,
            )
        )
        ax_title.text(x + 0.085, 0.18, t, ha="center", transform=ax_title.transAxes, color=THEME["muted"], fontsize=9)
        ax_title.text(x + 0.085, 0.10, v, ha="center", transform=ax_title.transAxes, color=c, fontsize=11, fontweight="bold")

    h = hourly_c[hourly_c["Hour"] <= MAIN_END].copy()
    h["Day"] = h["Hour"] // 24
    daily = h.groupby("Day").agg({"SellRev_CNY": "sum", "UsedRenewable_MW": "sum", "Curtailment_MW": "sum", "CarbonEmission_tCO2": "sum"})

    ax1 = fig.add_subplot(gs[1, :2])
    ax1.fill_between(daily.index, daily["SellRev_CNY"] / COST_SCALE, alpha=0.2, color=THEME["teal"])
    ax1.plot(daily.index, daily["SellRev_CNY"] / COST_SCALE, color=THEME["teal"], lw=2.2, label="售电收益")
    ax1.set_title("日售电收益曲线（×10⁸ CNY）")
    ax1.set_xlabel("Day")
    ax1.grid(True, alpha=0.45)

    ax2 = fig.add_subplot(gs[1, 2:])
    reg_eta = h.groupby("Region", group_keys=False).apply(
        lambda g: (g["UsedRenewable_MW"].sum() + g["GridSell_MW"].sum()) / max(g["AvailableRenewable_MW"].sum(), 1e-9) * 100,
        include_groups=False,
    ).reindex(REGIONS)
    bars = ax2.bar([REGION_CN[r] for r in REGIONS], reg_eta.values, color=[REGION_COLORS[r] for r in REGIONS], edgecolor="#94A3B8", lw=0.6)
    for b, v in zip(bars, reg_eta.values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax2.set_title("分区新能源利用率")
    ax2.set_ylim(0, 105)
    ax2.grid(True, axis="y", alpha=0.45)

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.stackplot(
        daily.index,
        daily["UsedRenewable_MW"] / 1e4,
        daily["Curtailment_MW"] / 1e4,
        labels=["消纳", "弃电"],
        colors=[THEME["lime"], THEME["rose"]],
        alpha=0.85,
    )
    ax3.set_title("日新能源消纳 vs 弃电（万MWh）")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.45)

    ax4 = fig.add_subplot(gs[2, 1])
    h["HoD"] = h["Hour"] % 24
    hod = h.groupby("HoD")["AI_IT_MW"].mean()
    ax4.plot(hod.index, hod.values, color=THEME["cyan"], lw=2.5)
    ax4.fill_between(hod.index, hod.values, alpha=0.15, color=THEME["cyan"])
    ax4.set_title("AI负荷日周期")
    ax4.set_xlabel("Hour of Day")
    ax4.grid(True, alpha=0.45)

    ax5 = fig.add_subplot(gs[2, 2])
    metrics = ["AI电费", "AI碳排", "利用率", "时延"]
    b_vals = [base_m["AI_attr_cost_CNY"] / 1e8, base_m["AI_attr_carbon_tCO2"] / 1e3, base_m["renewable_utilization"] * 100, base_m["mean_latency_ms"]]
    c_vals = [carb_m["AI_attr_cost_CNY"] / 1e8, carb_m["AI_attr_carbon_tCO2"] / 1e3, carb_m["renewable_utilization"] * 100, carb_m["mean_latency_ms"]]
    x = np.arange(len(metrics))
    ax5.bar(x - 0.18, b_vals, 0.36, label="基线", color=THEME["rose"], alpha=0.9, edgecolor="#94A3B8", lw=0.5)
    ax5.bar(x + 0.18, c_vals, 0.36, label="碳感知", color=THEME["teal"], alpha=0.9, edgecolor="#94A3B8", lw=0.5)
    ax5.set_xticks(x)
    ax5.set_xticklabels(metrics)
    ax5.set_title("AI归因指标对比")
    ax5.legend(fontsize=8)
    ax5.grid(True, axis="y", alpha=0.45)

    ax6 = fig.add_subplot(gs[2, 3])
    ax6.axis("off")
    txt = (
        f"系统购电: {carb_m['F1_cost_CNY']:.2e} CNY\n"
        f"系统碳排: {carb_m['F2_carbon_tCO2']:.0f} tCO2\n"
        f"弃电: {carb_m['F4_curtail_MWh']/1e4:.2f} 万MWh\n"
        f"平衡残差: {carb_m['balance_residual_max']:.2e}\n"
        f"调度耗时: {carb_m['elapsed_sec']:.1f}s"
    )
    ax6.text(0.05, 0.85, "系统总量（对照）", fontsize=11, fontweight="bold", color=THEME["amber"])
    ax6.text(0.05, 0.05, txt, fontsize=9.5, color=THEME["text"], va="bottom")

    return _save(fig, "01_hero_dashboard.png")


def plot_pareto_3d(pareto_df: pd.DataFrame, front_df: Optional[pd.DataFrame] = None):
    _style()
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        pareto_df["AI_attr_cost_CNY"] / 1e8,
        pareto_df["AI_attr_carbon_tCO2"] / 1e3,
        pareto_df["renewable_utilization"] * 100,
        c=pareto_df["migration_rate"] * 100,
        cmap="plasma",
        s=80,
        alpha=0.85,
        edgecolors="#64748B",
        linewidths=0.5,
    )
    if front_df is not None and len(front_df):
        ax.scatter(
            front_df["AI_attr_cost_CNY"] / 1e8,
            front_df["AI_attr_carbon_tCO2"] / 1e3,
            front_df["renewable_utilization"] * 100,
            c=THEME["teal"],
            s=200,
            marker="*",
            edgecolors="#334155",
            label="Pareto前沿",
        )
    ax.set_xlabel("AI电费 (×10⁸ CNY)")
    ax.set_ylabel("AI碳排 (×10³ tCO2)")
    ax.set_zlabel("新能源利用率 (%)")
    ax.set_title("多目标权重扫描 · 3D Pareto 空间")
    ax.view_init(elev=22, azim=-58)
    fig.colorbar(sc, ax=ax, shrink=0.55, label="迁移率 (%)")
    return _save(fig, "02_pareto_3d.png")


def plot_cpi_heatmap(hourly: pd.DataFrame):
    _style()
    h = hourly[hourly["Hour"] <= MAIN_END].copy()
    h["HoD"] = h["Hour"] % 24
    mat = h.groupby(["Region", "HoD"])["CPI"].mean().unstack("HoD").reindex(REGIONS)
    cmap = LinearSegmentedColormap.from_list("cpi", ["#059669", "#2563EB", "#DC2626"])
    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(mat.values, aspect="auto", cmap=cmap)
    ax.set_yticks(range(6))
    ax.set_yticklabels([REGION_CN[r] for r in REGIONS])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of Day")
    ax.set_title("碳-价-新能源联合指数 CPI 热力图（越低越优）")
    fig.colorbar(im, ax=ax, fraction=0.025).set_label("CPI")
    return _save(fig, "03_cpi_heatmap.png")


def plot_gpu_surface(hourly: pd.DataFrame):
    _style()
    h = hourly[hourly["Hour"] <= MAIN_END].copy()
    h["Day"] = h["Hour"] // 24
    mat = h.groupby(["Day", "Region"])["Utilization"].mean().unstack("Region").reindex(columns=REGIONS)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    im = ax.imshow(mat.values.T, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_yticks(range(6))
    ax.set_yticklabels([REGION_CN[r] for r in REGIONS])
    ax.set_xlabel("Day")
    ax.set_title("GPU利用率 · 区域×日 热力图")
    fig.colorbar(im, ax=ax, fraction=0.025).set_label("Utilization")
    return _save(fig, "04_gpu_util_heatmap.png")


def plot_migration_sankey_static(sched: pd.DataFrame):
    """导出三层 Sankey 至 figures（与 interactive 同源）."""
    from viz.sankey import make_migration_sankey_figure

    fig = make_migration_sankey_figure(sched)
    if fig is None:
        fig_empty, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "无迁移", ha="center")
        ax.axis("off")
        return _save(fig_empty, "05_migration_flow.png")

    path = FIG_DIR / "05_migration_sankey.png"
    try:
        fig.write_image(str(path), width=1200, height=680, scale=FIG_DPI / 96.0)
        print(f"  [fig] 05_migration_sankey.png ({FIG_DPI}dpi)")
    except Exception as e:
        print(f"  [fig] 05_migration_sankey.png skipped: {e}")

    # 保留 OD 条形图便于核对具体路径
    return plot_migration_od_bars(sched)


def plot_migration_od_bars(sched: pd.DataFrame):
    _style()
    mig = sched[sched["Migrated"] == 1]
    if len(mig) == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "无迁移", ha="center")
        ax.axis("off")
        return _save(fig, "05_migration_flow.png")

    od = mig.groupby(["SourceRegion", "ExecRegion"]).size().reset_index(name="Count").sort_values("Count", ascending=True)
    fig, ax = plt.subplots(figsize=(12, max(5, len(od) * 0.45)))
    colors = [REGION_COLORS.get(r["SourceRegion"], "#64748B") for _, r in od.iterrows()]
    labels = [f"{REGION_CN[r['SourceRegion']]} → {REGION_CN[r['ExecRegion']]}" for _, r in od.iterrows()]
    ax.barh(labels, od["Count"], color=colors, edgecolor="#94A3B8", height=0.7)
    for i, v in enumerate(od["Count"]):
        ax.text(v + 2, i, str(int(v)), va="center", fontsize=9)
    ax.set_xlabel("迁移次数")
    ax.set_title(f"跨区迁移路径明细（共 {len(mig)} 次）")
    ax.grid(True, axis="x", alpha=0.45)
    return _save(fig, "05_migration_flow.png")


def _prepare_gantt_df(
    sched: pd.DataFrame,
    h0: int,
    h1: int,
) -> Tuple[pd.DataFrame, float, dict, dict]:
    """窗内全部任务（无抽样）、gpu_max、cmaps、统计量."""
    df = sched.sort_values(["ExecRegion", "StartHour", "TaskID"]).copy()
    if "Duration_min" in df.columns:
        df["Span_h"] = df["Duration_min"] / 60.0
    else:
        df["Span_h"] = df["EndHour"] - df["StartHour"]
    df = df[(df["StartHour"] < h1) & (df["EndHour"] > h0)].copy()
    gpu_max = max(float(df["GPU_Demand"].max()), 1.0) if len(df) else 1.0
    cmaps = {
        "RealTimeInference": LinearSegmentedColormap.from_list("rt", ["#FEE2E2", "#DC2626", "#7F1D1D"]),
        "BatchInference": LinearSegmentedColormap.from_list("ba", ["#DBEAFE", "#2563EB", "#1E3A8A"]),
        "AITraining": LinearSegmentedColormap.from_list("ai", ["#FFEDD5", "#D97706", "#92400E"]),
    }
    stats = {
        "n_show": len(df),
        "n_closure_show": int((df["EndHour"] > MAIN_END + 1e-9).sum()) if len(df) else 0,
        "n_closure_all": int((df["EndHour"] > MAIN_END + 1e-9).sum()) if len(df) else 0,
        "n_mig_show": int((df["Migrated"] == 1).sum()) if len(df) and "Migrated" in df.columns else 0,
        "n_mig_all": int((sched["Migrated"] == 1).sum()) if "Migrated" in sched.columns else 0,
        "end_max": float(df["EndHour"].max()) if len(df) else 0.0,
    }
    return df, gpu_max, cmaps, stats


def _layout_gantt_bars(df: pd.DataFrame, gpu_max: float, cmaps: dict) -> Tuple[list, Dict, float, list]:
    """每条任务一行细条：patches、region_y、总高度、迁移条几何。"""
    lane_h = 0.14
    bar_h = 0.08
    lane_gap = 0.38
    y_cursor = 0.0
    region_y: Dict[str, Tuple[float, float]] = {}
    patches = []
    mig_rects = []
    short = {"RegionA": "A", "RegionB": "B", "RegionC": "C", "RegionD": "D", "RegionE": "E", "RegionF": "F"}

    for r in REGIONS:
        sub = df[df["ExecRegion"] == r].sort_values(["StartHour", "TaskID"])
        lane_top = y_cursor
        for _, row in sub.iterrows():
            tt = str(row["TaskType"])
            cm = cmaps.get(tt, cmaps["BatchInference"])
            intensity = 0.35 + 0.65 * (float(row["GPU_Demand"]) / gpu_max)
            color = cm(intensity)
            left = float(row["StartHour"])
            width = float(row["Span_h"])
            y_bar = y_cursor + (lane_h - bar_h) / 2
            patches.append(
                Rectangle((left, y_bar), width, bar_h, linewidth=0, facecolor=color, alpha=0.95)
            )
            if int(row.get("Migrated", 0)) == 1:
                src = short.get(str(row["SourceRegion"]), "?")
                dst = short.get(str(row["ExecRegion"]), "?")
                mig_rects.append((left, y_bar, width, bar_h, f"{src}→{dst}"))
            y_cursor += lane_h
        if len(sub) == 0:
            y_cursor += lane_h
        region_y[r] = (lane_top, y_cursor)
        y_cursor += lane_gap
    return patches, region_y, y_cursor - lane_gap + 0.35, mig_rects


def _decorate_gantt_ax(
    ax,
    region_y: Dict,
    y_top: float,
    h0: int,
    h1: int,
    stats: dict,
    show_ylabel: bool = True,
):
    for r in REGIONS:
        y0, y1 = region_y[r]
        if y1 <= y0:
            continue
        bg = REGION_COLORS[r]
        ax.add_patch(
            Rectangle(
                (h0 - 0.5, y0 - 0.06), CLOSURE_END - h0 + 2, y1 - y0 + 0.12,
                facecolor=bg, alpha=0.07, edgecolor=bg, linewidth=0.5, zorder=0,
            )
        )
        if show_ylabel:
            ax.text(h0 - 0.35, (y0 + y1) / 2, REGION_CN[r], fontsize=9, fontweight="bold", color=bg, va="center", ha="right")

    ax.axvspan(h0, GANTT_END + 1, color="#2563EB", alpha=0.04, zorder=0)
    ax.axvspan(GANTT_END + 1, min(GANTT_END + 7, h1), color="#DC2626", alpha=0.05, zorder=0)
    ax.axvline(GANTT_END + 1, color="#DC2626", ls=(0, (5, 4)), lw=1.8, alpha=0.85, zorder=2)
    ax.axvline(h0, color="#2563EB", ls=(0, (3, 3)), lw=1.2, alpha=0.6, zorder=2)
    if h1 >= SETTLEMENT:
        ax.axvline(SETTLEMENT, color="#991B1B", ls="-", lw=1.5, alpha=0.7, zorder=2)

    ax.set_xlim(h0 - 0.2, min(GANTT_END + 7.5, h1))
    ax.set_ylim(-0.5, y_top)
    ax.set_xlabel("时间 (小时)", fontsize=14, labelpad=8)
    ax.grid(True, axis="x", alpha=0.25, linestyle="-", linewidth=0.6)
    xt = list(range(h0, min(int(GANTT_END + 7), int(h1)) + 1, 2))
    ax.set_xticks(xt)
    ax.set_xticklabels([str(x) for x in xt], fontsize=13)
    ax.tick_params(axis="x", labelsize=13)
    ax.set_yticks([])


def plot_gantt_mig_compare(
    sched: pd.DataFrame,
    h0: int = GANTT_START,
    h1: int = SETTLEMENT,
    method_label: str = "CarbonAware",
    path_name: str = "06_gantt_mig_compare.png",
):
    """左：原图甘特；右：同数据 + 黑色框标注迁移任务；横向拼接."""
    _style()
    df, gpu_max, cmaps, stats = _prepare_gantt_df(sched, h0, h1)
    if len(df) == 0:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "窗内无任务", ha="center")
        ax.axis("off")
        return _save(fig, path_name)

    patches, region_y, y_top, mig_rects = _layout_gantt_bars(df, gpu_max, cmaps)
    fig_h = max(18, min(32, 2.2 + len(df) * 0.034))

    fig = plt.figure(figsize=(34, fig_h))
    fig.patch.set_facecolor(THEME["bg"])
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.065, 1],
        width_ratios=[1, 1, 0.045],
        hspace=0.06,
        wspace=0.06,
    )
    leg1 = fig.add_subplot(gs[0, 0])
    leg2 = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)
    cax = fig.add_subplot(gs[1, 2])
    for ax in (ax1, ax2):
        ax.set_facecolor("#F8FAFC")
    for lax in (leg1, leg2):
        lax.axis("off")
        lax.set_facecolor(THEME["bg"])

    # ── 左：原图（无迁移标注）──
    ax1.add_collection(PatchCollection(patches, match_original=True, zorder=3))
    _decorate_gantt_ax(ax1, region_y, y_top, h0, h1, stats, show_ylabel=True)
    h1_leg = [Patch(facecolor=TASK_COLORS[t], edgecolor="white", label=TASK_CN[t]) for t in TASK_TYPES]
    leg1.legend(handles=h1_leg, loc="center", ncol=3, fontsize=13, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # ── 右：黑框标迁移（底层条块与左图相同）──
    patches_r, _, _, mig_rects_r = _layout_gantt_bars(df, gpu_max, cmaps)
    ax2.add_collection(PatchCollection(patches_r, match_original=True, zorder=3))
    for left, y_bar, width, bar_h, lab in mig_rects_r:
        ax2.add_patch(
            Rectangle(
                (left, y_bar), width, bar_h,
                linewidth=0.7, edgecolor="#111111", facecolor="none", zorder=6,
            )
        )
        if width >= 0.6:
            ax2.text(left + 0.06, y_bar + bar_h / 2, lab, fontsize=5.5, color="#111111",
                     fontweight="bold", va="center", ha="left", zorder=7, clip_on=True)

    _decorate_gantt_ax(ax2, region_y, y_top, h0, h1, stats, show_ylabel=False)
    h2_leg = [
        Patch(facecolor="white", edgecolor="#111111", linewidth=2.6, label="跨区迁移任务"),
        Patch(facecolor="white", edgecolor="#111111", linewidth=2.6, label="框内文字=源区→执行区"),
    ]
    leg2.legend(handles=h2_leg, loc="center", ncol=2, fontsize=13, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    sm = plt.cm.ScalarMappable(cmap=cmaps["AITraining"], norm=plt.Normalize(0, gpu_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("GPU 需求 (色深)", fontsize=14)
    cbar.ax.tick_params(labelsize=13)

    supt = f"{h0}–{GANTT_END} 任务调度甘特 · 迁移对比（全量 {stats['n_show']} 条）"
    if method_label:
        supt += f"  [{method_label}]"
    fig.suptitle(supt, fontsize=20, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.93, bottom=0.10)
    path = FIG_DIR / path_name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor=THEME["bg"], edgecolor="none")
    plt.close(fig)
    print(f"  [fig] {path_name} ({FIG_DPI}dpi)")
    return path


def plot_gantt_elite(
    sched: pd.DataFrame,
    h0: int = GANTT_START,
    h1: int = SETTLEMENT,
    method_label: str = "CarbonAware",
    path_name: str = "06_gantt_closure.png",
):
    """单幅原图甘特（无迁移标注）."""
    _style()
    df, gpu_max, cmaps, stats = _prepare_gantt_df(sched, h0, h1)
    if len(df) == 0:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "窗内无任务", ha="center")
        ax.axis("off")
        return _save(fig, path_name)

    patches, region_y, y_top, _ = _layout_gantt_bars(df, gpu_max, cmaps)
    fig_h = max(18, min(32, 2.2 + len(df) * 0.034))
    fig = plt.figure(figsize=(16, fig_h))
    fig.patch.set_facecolor(THEME["bg"])
    gs = fig.add_gridspec(2, 2, height_ratios=[0.065, 1], width_ratios=[1, 0.045], hspace=0.06, wspace=0.04)
    leg_ax = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    cax = fig.add_subplot(gs[1, 1])
    leg_ax.axis("off")
    leg_ax.set_facecolor(THEME["bg"])
    ax.set_facecolor("#F8FAFC")
    ax.add_collection(PatchCollection(patches, match_original=True, zorder=3))
    _decorate_gantt_ax(ax, region_y, y_top, h0, h1, stats, show_ylabel=True)
    supt = f"{h0}–{GANTT_END} 任务调度甘特图（全量 {stats['n_show']} 条）"
    if method_label:
        supt += f"  [{method_label}]"
    fig.suptitle(supt, fontsize=20, fontweight="bold", y=0.98)
    handles = [Patch(facecolor=TASK_COLORS[t], edgecolor="white", label=TASK_CN[t]) for t in TASK_TYPES]
    leg_ax.legend(handles=handles, loc="center", ncol=3, fontsize=13, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    sm = plt.cm.ScalarMappable(cmap=cmaps["AITraining"], norm=plt.Normalize(0, gpu_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("GPU 需求 (色深)", fontsize=14)
    cbar.ax.tick_params(labelsize=13)
    fig.subplots_adjust(left=0.08, right=0.94, top=0.94, bottom=0.10)
    path = FIG_DIR / path_name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor=THEME["bg"], edgecolor="none")
    plt.close(fig)
    print(f"  [fig] {path_name} ({FIG_DPI}dpi)")
    return path


def plot_migration_gantt(sched: pd.DataFrame, path_name: str = "07_migration_gantt.png"):
    """仅展示跨区迁移任务：执行区泳道 + 源→目标标注（全量167条）."""
    _style()
    mig = sched[sched["Migrated"] == 1].sort_values(["ExecRegion", "StartHour"]).copy()
    if len(mig) == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "无迁移任务", ha="center")
        ax.axis("off")
        return _save(fig, path_name)

    if "Duration_min" in mig.columns:
        mig["Span_h"] = mig["Duration_min"] / 60.0
    else:
        mig["Span_h"] = mig["EndHour"] - mig["StartHour"]

    short = {"RegionA": "A", "RegionB": "B", "RegionC": "C", "RegionD": "D", "RegionE": "E", "RegionF": "F"}
    lane_h = 0.42
    lane_gap = 1.2
    y_cursor = 0.0
    region_y: Dict[str, Tuple[float, float]] = {}
    patches = []
    labels_pos = []

    gpu_max = max(float(mig["GPU_Demand"].max()), 1.0)
    cmap_ai = LinearSegmentedColormap.from_list("ai", ["#FFEDD5", "#D97706", "#92400E"])

    for r in REGIONS:
        sub = mig[mig["ExecRegion"] == r]
        top = y_cursor
        for _, row in sub.iterrows():
            intensity = 0.35 + 0.65 * (float(row["GPU_Demand"]) / gpu_max)
            color = cmap_ai(intensity)
            left, width = float(row["StartHour"]), float(row["Span_h"])
            y_bar = y_cursor + 0.04
            bh = lane_h - 0.08
            patches.append(
                FancyBboxPatch(
                    (left, y_bar), width, bh,
                    boxstyle="round,pad=0.015,rounding_size=0.06",
                    linewidth=1.8, edgecolor="#BE123C", facecolor=color, alpha=0.95,
                )
            )
            src = short.get(str(row["SourceRegion"]), "?")
            dst = short.get(str(row["ExecRegion"]), "?")
            labels_pos.append((left + min(width * 0.05, 0.15), y_bar + bh / 2, f"{src}→{dst}"))
            y_cursor += lane_h
        if len(sub) == 0:
            y_cursor += lane_h * 0.4
        region_y[r] = (top, y_cursor)
        y_cursor += lane_gap

    fig_h = max(7, min(14, 1.5 + len(mig) * 0.045))
    fig, ax = plt.subplots(figsize=(16, fig_h))
    ax.set_facecolor("#F8FAFC")

    for r in REGIONS:
        y0, y1 = region_y[r]
        if y1 <= y0:
            continue
        bg = REGION_COLORS[r]
        ax.add_patch(Rectangle((0, y0 - 0.1), 2410, y1 - y0 + 0.2, facecolor=bg, alpha=0.06, edgecolor=bg, lw=0.6, zorder=0))
        ax.text(-15, (y0 + y1) / 2, REGION_CN[r], fontsize=8, fontweight="bold", color=bg, va="center", ha="right")

    ax.axvline(GANTT_END + 1, color="#DC2626", ls=(0, (5, 4)), lw=1.5, alpha=0.8, zorder=1)
    ax.axvspan(GANTT_END + 1, CLOSURE_END + 1, color="#DC2626", alpha=0.04, zorder=0)

    ax.add_collection(PatchCollection(patches, match_original=True, zorder=3))
    for x, y, lab in labels_pos:
        ax.text(x, y, lab, fontsize=5.5, color="#9F1239", fontweight="bold", va="center", zorder=4, clip_on=True)

    ax.set_xlim(-20, 2410)
    ax.set_ylim(-0.3, y_cursor - lane_gap + 0.5)
    ax.set_xlabel("时间 (小时)", fontsize=11)
    ax.set_yticks([])
    ax.grid(True, axis="x", alpha=0.25)
    xt = list(range(0, 2407, 200))
    ax.set_xticks(xt)

    handles = [
        Patch(facecolor="#D97706", edgecolor="#BE123C", linewidth=2, label="迁移任务(执行区泳道)"),
        Patch(facecolor="white", edgecolor="#BE123C", linewidth=2, label="标注=源区→执行区"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=True, facecolor="white")
    fig.suptitle(f"跨区迁移任务甘特图（全量 {len(mig)} 条 · 均为 AI 训练）", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout()
    path = FIG_DIR / path_name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor=THEME["bg"], edgecolor="none")
    plt.close(fig)
    print(f"  [fig] {path_name} ({FIG_DPI}dpi)")
    return path


def plot_kpi_compare(base_m: Dict, carb_m: Dict, path_name: str = "02_kpi_compare.png"):
    """Baseline vs CarbonAware 核心 KPI，保证图号连续。"""
    _style()
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    specs = [
        ("AI购电 (CNY)", base_m["AI_attr_cost_CNY"], carb_m["AI_attr_cost_CNY"], True),
        ("AI碳排 (tCO2)", base_m["AI_attr_carbon_tCO2"], carb_m["AI_attr_carbon_tCO2"], True),
        ("新能源利用率 (%)", base_m["renewable_utilization"] * 100, carb_m["renewable_utilization"] * 100, False),
        ("迁移次数", base_m.get("n_migrations", 0), carb_m.get("n_migrations", 0), False),
    ]
    for ax, (title, b, c, lower_better) in zip(axes, specs):
        bars = ax.bar(["Baseline", "CarbonAware"], [b, c], color=[THEME["muted"], THEME["teal"]], edgecolor="white", width=0.62)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
        for bar, val in zip(bars, [b, c]):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        if lower_better and b:
            ax.text(0.5, 0.92, f"改善 {(b-c)/abs(b)*100:.1f}%", transform=ax.transAxes, ha="center", color=THEME["teal"], fontsize=9)
    fig.suptitle("问题2 · Baseline vs CarbonAware 核心指标", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_all_static(base_pack: Dict, carb_pack: Dict, pareto_df: Optional[pd.DataFrame] = None, front_df: Optional[pd.DataFrame] = None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bm, cm = base_pack["metrics"], carb_pack["metrics"]
    hc = cm["hourly"]
    print(f"[viz-static] generating ({FIG_DPI}dpi, white bg) ...")
    plot_hero_dashboard(bm, cm, hc)
    plot_kpi_compare(bm, cm)
    if pareto_df is not None and len(pareto_df):
        plot_pareto_3d(pareto_df, front_df)
    plot_cpi_heatmap(hc)
    plot_gpu_surface(hc)
    plot_migration_sankey_static(carb_pack["sched"])
    plot_gantt_mig_compare(carb_pack["sched"], method_label="CarbonAware")
    plot_gantt_elite(carb_pack["sched"], method_label="CarbonAware", path_name="06_gantt_closure.png")
    print("[viz-static] done.")
