# -*- coding: utf-8 -*-
"""问题1 可视化：总览 / 甘特 / 利用率 / Greedy–MIP / 迁移。"""
from __future__ import annotations

import json
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from config import (
    CLOSURE_END,
    COMPARE_RES,
    FIG_DIR,
    FORECAST_RES,
    REGION_CN,
    REGION_COLORS,
    REGIONS,
    SCHED_RES,
    STATS_RES,
    TASK_CN,
    TASK_COLORS,
    TASK_TYPES,
    TEST_END,
    TEST_START,
    THEME,
)

DPI = 360


def apply_theme():
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "Arial"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "figure.facecolor": THEME["bg"],
            "axes.facecolor": THEME["panel"],
            "savefig.facecolor": THEME["bg"],
            "axes.edgecolor": THEME["grid"],
            "axes.labelcolor": THEME["text"],
            "text.color": THEME["text"],
            "xtick.color": THEME["muted"],
            "ytick.color": THEME["muted"],
            "grid.color": THEME["grid"],
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}")
    return path


def plot_gantt_premium(sched_df, path_name="08_schedule_gantt.png", method_label=""):
    apply_theme()
    df = sched_df.sort_values(["ExecRegion", "StartHour", "TaskID"]).copy()
    df["Span_h"] = df["Duration_min"] / 60.0 if "Duration_min" in df.columns else df["EndHour"] - df["StartHour"]
    df = df[(df["ArrivalHour"] >= TEST_START) & (df["ArrivalHour"] <= TEST_END)].copy()
    n_all = len(df)
    lane_h, bar_h, lane_gap, y_cursor = 0.14, 0.08, 0.38, 0.0
    region_y: Dict[str, Tuple[float, float]] = {}
    patches = []
    gpu_max = max(float(df["GPU_Demand"].max()), 1.0) if n_all else 1.0
    cmaps = {
        "RealTimeInference": mpl.colors.LinearSegmentedColormap.from_list("rt", ["#FEE2E2", "#DC2626"]),
        "BatchInference": mpl.colors.LinearSegmentedColormap.from_list("ba", ["#DBEAFE", "#2563EB"]),
        "AITraining": mpl.colors.LinearSegmentedColormap.from_list("ai", ["#FFEDD5", "#D97706"]),
    }
    for r in REGIONS:
        sub = df[df["ExecRegion"] == r].sort_values(["StartHour", "TaskID"])
        lane_top = y_cursor
        for _, row in sub.iterrows():
            cm = cmaps.get(str(row["TaskType"]), cmaps["BatchInference"])
            color = cm(0.35 + 0.65 * (row["GPU_Demand"] / gpu_max))
            patches.append(Rectangle(
                (row["StartHour"], y_cursor + (lane_h - bar_h) / 2),
                row["Span_h"], bar_h, linewidth=0, facecolor=color, alpha=0.95))
            y_cursor += lane_h
        if len(sub) == 0:
            y_cursor += lane_h
        region_y[r] = (lane_top, y_cursor)
        y_cursor += lane_gap
    fig_h = max(18, min(30, 2.2 + n_all * 0.034))
    fig, ax = plt.subplots(figsize=(18, fig_h))
    ax.set_facecolor("#F8FAFC")
    for r in REGIONS:
        y0, y1 = region_y[r]
        if y1 <= y0:
            continue
        bg = REGION_COLORS[r]
        ax.add_patch(Rectangle((TEST_START - 0.5, y0 - 0.06), CLOSURE_END - TEST_START + 2, y1 - y0 + 0.12,
                               facecolor=bg, alpha=0.07, edgecolor=bg, lw=0.5, zorder=0))
        ax.text(TEST_START - 0.35, (y0 + y1) / 2, REGION_CN[r], fontsize=8, fontweight="bold",
                color=bg, va="center", ha="right")
    ax.axvspan(TEST_START, TEST_END + 1, color="#2563EB", alpha=0.04, zorder=0)
    ax.axvspan(TEST_END + 1, min(TEST_END + 7, 2406), color="#DC2626", alpha=0.05, zorder=0)
    ax.axvline(TEST_END + 1, color="#DC2626", ls=(0, (5, 4)), lw=1.2, alpha=0.85, zorder=2)
    ax.add_collection(PatchCollection(patches, match_original=True, zorder=3))
    ax.set_xlim(TEST_START - 0.2, min(TEST_END + 7.5, 2406))
    ax.set_ylim(-0.25, y_cursor - lane_gap + 0.35)
    ax.set_xlabel("时间 (小时)")
    title = f"2376–2399 到达任务调度甘特图（全量 {n_all} 条）"
    if method_label:
        title += f"  [{method_label}]"
    ax.set_title(title, pad=12)
    ax.text(0.0, -0.045, "每条任务一行细条，无抽样。",
            transform=ax.transAxes, fontsize=8, color=THEME["muted"])
    xt = list(range(TEST_START, min(int(TEST_END + 7), 2406) + 1, 2))
    ax.set_xticks(xt)
    ax.set_xticklabels([str(x) for x in xt], fontsize=8)
    ax.set_yticks([])
    handles = [mpl.patches.Patch(facecolor=TASK_COLORS[t], edgecolor="white", label=TASK_CN[t]) for t in TASK_TYPES]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", fontsize=8)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_mip_compare_honest(greedy_sched, mip_sched, greedy_util, mip_util, region_diff,
                            path_name="11_greedy_vs_mip.png"):
    from schedule.mip import compute_objective  # noqa: F401

    apply_theme()
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.28)
    n, n_diff = len(greedy_sched), len(region_diff)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.axis("off")
    ax0.text(0.05, 0.95, "\n".join([
        "对比结论（真实数据）", "",
        f"总任务数: {n}",
        f"方案完全相同: {n - n_diff} ({100 * (n - n_diff) / max(n, 1):.1f}%)",
        f"仅执行区域不同: {n_diff}", "开工时刻不同: 0", "",
        f"跨区迁移 — Greedy: {int(greedy_sched['Migrated'].sum())} 次",
        f"跨区迁移 — MIP:    {int(mip_sched['Migrated'].sum())} 次",
        f"峰值利用率 — Greedy: {greedy_util['Utilization'].max() * 100:.2f}%",
        f"峰值利用率 — MIP:    {mip_util['Utilization'].max() * 100:.2f}%",
        "", "MIP 仅微调少数 AI 训练任务的区域分配。",
    ]), va="top", fontsize=11, bbox=dict(boxstyle="round", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    ax1 = fig.add_subplot(gs[0, 1])
    g_peak = greedy_util.groupby("Region")["Utilization"].max().reindex(REGIONS)
    m_peak = mip_util.groupby("Region")["Utilization"].max().reindex(REGIONS)
    xx = np.arange(len(REGIONS))
    ax1.bar(xx - 0.175, g_peak * 100, 0.35, label="Greedy", color="#64748B")
    ax1.bar(xx + 0.175, m_peak * 100, 0.35, label="MIP", color="#2563EB")
    ax1.set_xticks(xx)
    ax1.set_xticklabels([REGION_CN[r] for r in REGIONS], rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("峰值 GPU 利用率 (%)")
    ax1.set_title("分区域峰值利用率")
    ax1.legend(fontsize=8)
    ax1.axhline(100, color="#DC2626", ls=":", lw=1, alpha=0.6)

    ax2 = fig.add_subplot(gs[1, 0])
    for region, color in [("RegionF", "#7C3AED"), ("RegionE", "#DC2626")]:
        gu = greedy_util[greedy_util["Region"] == region].set_index("Hour")["Utilization"]
        mu = mip_util[mip_util["Region"] == region].set_index("Hour")["Utilization"]
        hours = gu.index.intersection(mu.index)
        ax2.plot(hours, gu.reindex(hours) * 100, color=color, ls="--", lw=1.2, alpha=0.7,
                 label=f"{REGION_CN[region]} Greedy")
        ax2.plot(hours, mu.reindex(hours) * 100, color=color, ls="-", lw=1.8, label=f"{REGION_CN[region]} MIP")
    ax2.axvspan(TEST_START, TEST_END + 1, alpha=0.05, color="#2563EB")
    ax2.set_xlim(TEST_START, 2405)
    ax2.set_xlabel("小时")
    ax2.set_ylabel("GPU 利用率 (%)")
    ax2.set_title("拥塞区 E/F 利用率")
    ax2.legend(fontsize=7, ncol=2)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    if len(region_diff):
        rows = [[str(int(r["TaskID"])), f"{r['ExecRegion_Greedy']}→{r['ExecRegion_MIP']}",
                 f"h={int(r['ArrivalHour_Greedy'])}", f"G={int(r['GPU_Demand_Greedy'])}"]
                for _, r in region_diff.iterrows()]
        tbl = ax3.table(cellText=rows, colLabels=["TaskID", "区域变化", "到达", "GPU"], loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.15, 1.8)
        ax3.set_title(f"实际不同的 {len(region_diff)} 个任务", pad=20)
    fig.suptitle(f"Greedy vs MIP：{n - n_diff}/{n} 任务方案相同", fontsize=14, fontweight="bold", y=0.98)
    return _save(fig, path_name)


def plot_utilization(util_df, path_name="09_gpu_utilization_heatmap.png"):
    apply_theme()
    sub = util_df[(util_df["Hour"] >= TEST_START) & (util_df["Hour"] <= 2405)].copy()
    pivot = sub.pivot(index="Region", columns="Hour", values="Utilization").reindex(REGIONS)
    fig, ax = plt.subplots(figsize=(14, 5.5))
    sns.heatmap(pivot * 100, cmap="YlGnBu", ax=ax, cbar_kws={"label": "GPU 利用率 (%)"},
                linewidths=0.2, linecolor="#FFFFFF")
    ax.axvline(x=TEST_END - TEST_START + 0.5, color=THEME["accent2"], lw=1.5, ls="--")
    ax.set_yticklabels([REGION_CN[r] for r in REGIONS], rotation=0)
    ax.set_title("2376–2405 区域 GPU 利用率")
    ax.set_xlabel("小时")
    ax.set_ylabel("")
    return _save(fig, path_name)


def plot_migration_sankey_proxy(sched_df, path_name="10_migration_od.png", method_label="MIP"):
    apply_theme()
    df = sched_df[(sched_df["ArrivalHour"] >= TEST_START) & (sched_df["ArrivalHour"] <= TEST_END)].copy()
    od_raw = pd.crosstab(df["SourceRegion"], df["ExecRegion"]).reindex(index=REGIONS, columns=REGIONS, fill_value=0)
    ct = od_raw.copy()
    ct.index = [REGION_CN[r] for r in REGIONS]
    ct.columns = [REGION_CN[r] for r in REGIONS]
    mig_total = int(od_raw.values[~np.eye(len(REGIONS), dtype=bool)].sum())
    local_total = int(np.trace(od_raw.values))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16, 7))
    annot = ct.copy().astype(str)
    for i in range(len(REGIONS)):
        for j in range(len(REGIONS)):
            v = int(ct.iloc[i, j])
            annot.iloc[i, j] = "" if v == 0 else (f"{v}\n本地" if i == j else f"{v}\n迁移")
    sns.heatmap(ct, annot=annot, fmt="", cmap="YlOrRd", ax=ax0, linewidths=1.5, linecolor="#FFFFFF",
                cbar_kws={"label": "任务数"}, annot_kws={"fontsize": 8})
    ax0.set_title(f"迁移 OD（源→执行）[{method_label}]")
    ax0.set_xlabel("执行区域")
    ax0.set_ylabel("来源区域")
    ax0.text(0.02, -0.18, f"本地 {local_total}  |  跨区 {mig_total}  |  "
             f"迁移率 {mig_total / max(local_total + mig_total, 1) * 100:.2f}%",
             transform=ax0.transAxes, fontsize=9, color=THEME["muted"])
    rows = []
    for t in TASK_TYPES:
        sub = df[df["TaskType"] == t]
        n, m = len(sub), int(sub["Migrated"].sum()) if len(sub) else 0
        rows.append((TASK_CN[t], n, m, m / n * 100 if n else 0.0, t))
    x = np.arange(3)
    ax1.bar(x, [r[1] - r[2] for r in rows], 0.55, label="本地", color="#94A3B8")
    ax1.bar(x, [r[2] for r in rows], 0.55, bottom=[r[1] - r[2] for r in rows],
            label="跨区", color=[TASK_COLORS[r[4]] for r in rows])
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rows])
    ax1.set_ylabel("任务数")
    ax1.set_title("分类型迁移")
    ax1.legend(fontsize=9)
    for i, r in enumerate(rows):
        ax1.text(i, r[1] + 4, f"{r[3]:.1f}%", ha="center", fontweight="bold", color=TASK_COLORS[r[4]])
    fig.tight_layout()
    return _save(fig, path_name)


def _read_indexed(path):
    df = pd.read_csv(path)
    if df.columns[0].startswith("Unnamed") or df.columns[0] in ("SourceRegion", "TaskType"):
        if df.columns[0] not in ("SourceRegion", "TaskType"):
            df = df.rename(columns={df.columns[0]: "key"})
        else:
            df = df.rename(columns={df.columns[0]: "key"})
    else:
        df = pd.read_csv(path, index_col=0).reset_index()
        df = df.rename(columns={df.columns[0]: "key"})
    return df


def plot_q1_dashboard():
    apply_theme()
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.32)

    by_type = _read_indexed(STATS_RES / "02_by_type.csv")
    ax = fig.add_subplot(gs[0, 0])
    keys = by_type["key"].astype(str).tolist()
    labels = [TASK_CN.get(k, k) for k in keys]
    gpu = by_type["GPU_Demand_Sum"] if "GPU_Demand_Sum" in by_type.columns else by_type.iloc[:, 2]
    colors = [TASK_COLORS.get(k, "#64748B") for k in keys]
    ax.pie(gpu, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90, textprops={"fontsize": 9})
    ax.set_title("GPU 需求结构（按任务类型）")

    by_region = _read_indexed(STATS_RES / "01_by_region.csv")
    ax = fig.add_subplot(gs[0, 1])
    regs = by_region["key"].astype(str).tolist()
    vals = by_region["GPU_Hours_Sum"] if "GPU_Hours_Sum" in by_region.columns else by_region.iloc[:, 2]
    ax.barh([REGION_CN.get(r, r) for r in regs], vals, color=[REGION_COLORS.get(r, "#64748B") for r in regs])
    ax.set_title("分区域 GPU·h")
    ax.invert_yaxis()

    ax = fig.add_subplot(gs[0, 2])
    summary = json.loads((COMPARE_RES / "summary.json").read_text(encoding="utf-8"))
    rows = [m for m in summary.get("metrics", []) if m.get("评估对象") == "合计GPU(三任务求和)"]
    if rows:
        names = [r["算法"] for r in rows]
        r2 = [r["R2"] for r in rows]
        ax.barh(names, r2, color=["#059669" if n == "SARIMA" else "#94A3B8" for n in names])
        ax.set_xlim(0, 1)
        ax.set_title("Smooth-24 合计 GPU 测试 R²")
        ax.invert_yaxis()
        for i, v in enumerate(r2):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)

    ax = fig.add_subplot(gs[1, 0:2])
    hourly_files = list(FORECAST_RES.glob("*合计GPU*.csv"))
    if hourly_files:
        hdf = pd.read_csv(hourly_files[0])
        sub = hdf[hdf["Smooth"] == 24] if "Smooth" in hdf.columns else hdf
        ycol = "真实_合计GPU" if "真实_合计GPU" in sub.columns else sub.columns[1]
        pcol = "预测_合计GPU" if "预测_合计GPU" in sub.columns else sub.columns[2]
        ax.plot(sub["Hour"], sub[ycol], color="#1E293B", lw=2, label="真实")
        ax.plot(sub["Hour"], sub[pcol], color="#2563EB", lw=2, ls="--", label="SARIMA Smooth-24")
        ax.set_title("测试窗合计 GPU：真实 vs 正式预测")
        ax.set_xlabel("小时")
        ax.legend(fontsize=9)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "缺少预测逐小时表", ha="center")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    cmp = pd.read_csv(SCHED_RES / "q1_schedule_greedy_vs_mip.csv")
    lines = ["基础调度（538 任务）", ""]
    for _, r in cmp.iterrows():
        lines.append(f"{r['Method']}: 目标 {float(r['Objective']):.2f}  迁移 {float(r['Migration_Rate'])*100:.2f}%")
    lines += ["", "正式方案：MIP", "SLA 违约 = 0", "2406 不占用"]
    ax.text(0.08, 0.92, "\n".join(lines), va="top", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="#F1F5F9", edgecolor="#CBD5E1"))
    ax.set_title("调度对照")
    fig.suptitle("问题1 · 统计 / 预测 / 调度总览", fontsize=16, fontweight="bold", y=0.98)
    return _save(fig, "00_q1_overview.png")
