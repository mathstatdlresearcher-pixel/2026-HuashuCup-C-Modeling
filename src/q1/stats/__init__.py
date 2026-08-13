# -*- coding: utf-8 -*-
"""Q1 小问一：GPU 需求统计分析与可视化（重做版）。

分析维度：
1. 各区域任务量、GPU 需求量、GPU-hour 占比
2. 三类任务需求差异
3. 每小时平均 / 标准差 / 峰值 / P95
4. 24h 日周期与 168h 周周期
5. 六区域负荷不均衡
6. 三类任务 GPU_Demand、Duration 分布
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch


from config import (  # noqa: E402
    DATA_DIR,
    PKG_ROOT,
    REGION_CN,
    REGION_COLORS,
    REGIONS,
    STATS_FIG,
    STATS_RES,
    TASK_CN,
    TASK_COLORS,
    TASK_TYPES,
    THEME,
)
from data import load_all  # noqa: E402

ROOT = PKG_ROOT
OUT_FIG = STATS_FIG
OUT_RES = STATS_RES
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_RES.mkdir(parents=True, exist_ok=True)

REGION_SHORT = {r: r.replace("Region", "") for r in REGIONS}


def apply_theme():
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "Arial Unicode MS", "DejaVu Sans"],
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
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig, name: str) -> Path:
    path = OUT_FIG / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  fig -> {path.relative_to(ROOT)}")
    return path


def prepare_workload(workload: pd.DataFrame) -> pd.DataFrame:
    w = workload.copy()
    # 物理 GPU·h：按实际分钟折算，避免 ceil 带来的离散偏差
    w["Duration_h"] = w["EstimatedDuration_min"] / 60.0
    w["GPU_Hours"] = w["GPU_Demand"] * w["Duration_h"]
    w["HourOfDay"] = w["ArrivalHour"] % 24
    w["DayOfWeek"] = (w["ArrivalHour"] // 24) % 7
    w["WeekHour"] = w["ArrivalHour"] % 168
    return w


def build_hourly_total(w: pd.DataFrame) -> pd.DataFrame:
    hours = np.arange(0, 2400)
    g = (
        w.groupby("ArrivalHour")
        .agg(
            TaskCount=("TaskID", "count"),
            GPU_Demand=("GPU_Demand", "sum"),
            GPU_Hours=("GPU_Hours", "sum"),
        )
        .reindex(hours, fill_value=0)
        .reset_index()
        .rename(columns={"index": "ArrivalHour"})
    )
    if "ArrivalHour" not in g.columns:
        g = g.rename(columns={g.columns[0]: "ArrivalHour"})
    return g


def build_hourly_by_type(w: pd.DataFrame) -> pd.DataFrame:
    hours = np.arange(0, 2400)
    rows = []
    for tau in TASK_TYPES:
        s = (
            w[w["TaskType"] == tau]
            .groupby("ArrivalHour")["GPU_Demand"]
            .sum()
            .reindex(hours, fill_value=0)
        )
        rows.append(pd.DataFrame({"ArrivalHour": hours, "TaskType": tau, "GPU_Demand": s.values}))
    return pd.concat(rows, ignore_index=True)


def build_hourly_by_region(w: pd.DataFrame) -> pd.DataFrame:
    hours = np.arange(0, 2400)
    rows = []
    for r in REGIONS:
        s = (
            w[w["SourceRegion"] == r]
            .groupby("ArrivalHour")["GPU_Demand"]
            .sum()
            .reindex(hours, fill_value=0)
        )
        rows.append(pd.DataFrame({"ArrivalHour": hours, "SourceRegion": r, "GPU_Demand": s.values}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table_by_region(w: pd.DataFrame) -> pd.DataFrame:
    tot_tasks = len(w)
    tot_gpu = w["GPU_Demand"].sum()
    tot_gph = w["GPU_Hours"].sum()
    df = (
        w.groupby("SourceRegion", observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
            Duration_Mean_min=("EstimatedDuration_min", "mean"),
        )
        .reindex(REGIONS)
    )
    df["TaskShare_%"] = 100 * df["Tasks"] / tot_tasks
    df["GPU_DemandShare_%"] = 100 * df["GPU_Demand_Sum"] / tot_gpu
    df["GPU_HourShare_%"] = 100 * df["GPU_Hours_Sum"] / tot_gph
    df["RegionCN"] = [REGION_CN[r] for r in df.index]
    return df


def table_by_type(w: pd.DataFrame) -> pd.DataFrame:
    tot_tasks = len(w)
    tot_gpu = w["GPU_Demand"].sum()
    tot_gph = w["GPU_Hours"].sum()
    df = (
        w.groupby("TaskType", observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            GPU_Demand_Std=("GPU_Demand", "std"),
            GPU_Demand_P95=("GPU_Demand", lambda s: np.percentile(s, 95)),
            Duration_Mean_min=("EstimatedDuration_min", "mean"),
            Duration_Std_min=("EstimatedDuration_min", "std"),
            Duration_P95_min=("EstimatedDuration_min", lambda s: np.percentile(s, 95)),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
            MaxLatency_Mean=("MaxLatency_ms", "mean"),
        )
        .reindex(TASK_TYPES)
    )
    df["TaskShare_%"] = 100 * df["Tasks"] / tot_tasks
    df["GPU_DemandShare_%"] = 100 * df["GPU_Demand_Sum"] / tot_gpu
    df["GPU_HourShare_%"] = 100 * df["GPU_Hours_Sum"] / tot_gph
    df["TaskCN"] = [TASK_CN[t] for t in df.index]
    return df


def table_region_type(w: pd.DataFrame) -> pd.DataFrame:
    df = (
        w.groupby(["SourceRegion", "TaskType"], observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
        )
        .reset_index()
    )
    return df


def table_hourly_summary(hourly: pd.DataFrame, value_col: str = "GPU_Demand") -> pd.Series:
    s = hourly[value_col].astype(float)
    return pd.Series(
        {
            "Mean": s.mean(),
            "Std": s.std(ddof=1),
            "Min": s.min(),
            "P50": s.median(),
            "P95": np.percentile(s, 95),
            "Max": s.max(),
            "CV": s.std(ddof=1) / (s.mean() + 1e-12),
            "PeakToMean": s.max() / (s.mean() + 1e-12),
        }
    )


def table_hod_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.copy()
    h["HourOfDay"] = h["ArrivalHour"] % 24
    g = h.groupby("HourOfDay")["GPU_Demand"]
    out = pd.DataFrame(
        {
            "Mean": g.mean(),
            "Std": g.std(ddof=1),
            "P95": g.quantile(0.95),
            "Max": g.max(),
            "Min": g.min(),
        }
    )
    return out


def table_week_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.copy()
    h["WeekHour"] = h["ArrivalHour"] % 168
    g = h.groupby("WeekHour")["GPU_Demand"]
    return pd.DataFrame({"Mean": g.mean(), "Std": g.std(ddof=1), "P95": g.quantile(0.95)})


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x) / (n * x.sum())) - (n + 1) / n)


def table_imbalance(by_region: pd.DataFrame, hourly_region: pd.DataFrame) -> dict:
    shares = by_region["GPU_HourShare_%"].to_numpy() / 100.0
    demand_shares = by_region["GPU_DemandShare_%"].to_numpy() / 100.0
    # 小时级区域份额的波动
    pivot = hourly_region.pivot(index="ArrivalHour", columns="SourceRegion", values="GPU_Demand").reindex(columns=REGIONS).fillna(0)
    row_sum = pivot.sum(axis=1).replace(0, np.nan)
    share_mat = pivot.div(row_sum, axis=0)
    mean_share = share_mat.mean()
    cv_share = share_mat.std(ddof=1) / (mean_share + 1e-12)

    # HHI / Gini on GPU-hour totals
    hhi = float(np.sum(shares ** 2))
    return {
        "GPU_Hour_Gini": gini(by_region["GPU_Hours_Sum"].to_numpy()),
        "GPU_Demand_Gini": gini(by_region["GPU_Demand_Sum"].to_numpy()),
        "GPU_Hour_HHI": hhi,
        "Top3_GPU_HourShare_%": float(by_region["GPU_HourShare_%"].nlargest(3).sum()),
        "East_ABC_GPU_HourShare_%": float(by_region.loc[["RegionA", "RegionB", "RegionC"], "GPU_HourShare_%"].sum()),
        "West_DEF_GPU_HourShare_%": float(by_region.loc[["RegionD", "RegionE", "RegionF"], "GPU_HourShare_%"].sum()),
        "RegionHourShare_Mean": mean_share.to_dict(),
        "RegionHourShare_CV": cv_share.to_dict(),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_region_overview(by_region: pd.DataFrame):
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    x = np.arange(len(REGIONS))
    labels = [REGION_SHORT[r] for r in REGIONS]
    colors = [REGION_COLORS[r] for r in REGIONS]

    # tasks
    ax = axes[0]
    vals = by_region["Tasks"].to_numpy()
    bars = ax.bar(x, vals, color=colors, edgecolor="white", width=0.72)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("任务数")
    ax.set_title("各区域任务量")
    for b, v, p in zip(bars, vals, by_region["TaskShare_%"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{p:.1f}%", ha="center", va="bottom", fontsize=8)

    # GPU demand
    ax = axes[1]
    vals = by_region["GPU_Demand_Sum"].to_numpy() / 1e3
    bars = ax.bar(x, vals, color=colors, edgecolor="white", width=0.72)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("累计 GPU 需求 (×10³)")
    ax.set_title("各区域 GPU 需求量")
    for b, v, p in zip(bars, vals, by_region["GPU_DemandShare_%"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{p:.1f}%", ha="center", va="bottom", fontsize=8)

    # GPU-hour share pie-like bars
    ax = axes[2]
    vals = by_region["GPU_HourShare_%"].to_numpy()
    bars = ax.bar(x, vals, color=colors, edgecolor="white", width=0.72)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GPU·h 占比 (%)")
    ax.set_title("各区域 GPU·h 占比")
    ax.axhline(100 / 6, color=THEME["muted"], ls="--", lw=1, label="均匀基准 16.7%")
    ax.legend(fontsize=8, loc="upper left")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("六区域任务量 · GPU需求 · GPU·h 结构", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "01_region_tasks_gpu_gpuhour.png")


def fig_type_diff(by_type: pd.DataFrame):
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    x = np.arange(len(TASK_TYPES))
    labels = [TASK_CN[t] for t in TASK_TYPES]
    colors = [TASK_COLORS[t] for t in TASK_TYPES]

    ax = axes[0]
    vals = by_type["Tasks"].to_numpy()
    ax.bar(x, vals, color=colors, edgecolor="white", width=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("任务数量")
    ax.set_ylabel("任务数")
    for i, (v, p) in enumerate(zip(vals, by_type["TaskShare_%"])):
        ax.text(i, v, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    vals = by_type["GPU_Demand_Sum"].to_numpy() / 1e3
    ax.bar(x, vals, color=colors, edgecolor="white", width=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("累计 GPU 需求")
    ax.set_ylabel("×10³")
    for i, (v, p) in enumerate(zip(vals, by_type["GPU_DemandShare_%"])):
        ax.text(i, v, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    ax = axes[2]
    means = by_type["GPU_Demand_Mean"].to_numpy()
    stds = by_type["GPU_Demand_Std"].to_numpy()
    ax.bar(x, means, yerr=stds, color=colors, edgecolor="white", width=0.65, capsize=4, error_kw={"lw": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("单任务 GPU 均值±标准差")
    ax.set_ylabel("GPU / 任务")
    for i, v in enumerate(means):
        ax.text(i, v + stds[i] * 0.05, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("三类任务需求差异：数量均衡，算力高度不均", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "02_tasktype_demand_diff.png")


def fig_region_type_stacked(by_rt: pd.DataFrame):
    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    piv_gpu = by_rt.pivot(index="SourceRegion", columns="TaskType", values="GPU_Demand_Sum").reindex(
        index=REGIONS, columns=TASK_TYPES
    )
    piv_gph = by_rt.pivot(index="SourceRegion", columns="TaskType", values="GPU_Hours_Sum").reindex(
        index=REGIONS, columns=TASK_TYPES
    )

    x = np.arange(len(REGIONS))
    labels = [REGION_SHORT[r] for r in REGIONS]
    bottom = np.zeros(len(REGIONS))
    for tau in TASK_TYPES:
        vals = piv_gpu[tau].to_numpy() / 1e3
        axes[0].bar(x, vals, bottom=bottom, color=TASK_COLORS[tau], label=TASK_CN[tau], edgecolor="white", width=0.72)
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("累计 GPU 需求 (×10³)")
    axes[0].set_title("区域 × 类型：GPU 需求堆叠")
    axes[0].legend(fontsize=8)

    bottom = np.zeros(len(REGIONS))
    for tau in TASK_TYPES:
        vals = piv_gph[tau].to_numpy() / 1e3
        axes[1].bar(x, vals, bottom=bottom, color=TASK_COLORS[tau], label=TASK_CN[tau], edgecolor="white", width=0.72)
        bottom += vals
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("累计 GPU·h (×10³)")
    axes[1].set_title("区域 × 类型：GPU·h 堆叠")
    axes[1].legend(fontsize=8)

    fig.suptitle("空间—类型交叉结构：训练负荷向 D/E/F 集中", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "03_region_type_stacked.png")


def fig_hourly_stats(hourly: pd.DataFrame, by_type_hourly: pd.DataFrame):
    apply_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))

    # overall box-like summary bars
    ax = axes[0, 0]
    summ = table_hourly_summary(hourly)
    keys = ["Mean", "Std", "P95", "Max"]
    vals = [summ[k] for k in keys]
    cols = [THEME["accent"], THEME["accent6"], THEME["accent4"], THEME["accent2"]]
    bars = ax.bar(keys, vals, color=cols, edgecolor="white", width=0.62)
    ax.set_title("合计 GPU 小时序列：均值 / 标准差 / P95 / 峰值")
    ax.set_ylabel("GPU 需求 / h")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    # by type
    ax = axes[0, 1]
    rows = []
    for tau in TASK_TYPES:
        sub = by_type_hourly[by_type_hourly["TaskType"] == tau]
        s = table_hourly_summary(sub)
        rows.append({"TaskType": TASK_CN[tau], **s.to_dict()})
    tdf = pd.DataFrame(rows).set_index("TaskType")
    tdf[["Mean", "Std", "P95", "Max"]].plot(kind="bar", ax=ax, color=[THEME["accent"], THEME["accent6"], THEME["accent4"], THEME["accent2"]], edgecolor="white", width=0.78)
    ax.set_title("分类型小时序列统计")
    ax.set_xlabel("")
    ax.set_ylabel("GPU 需求 / h")
    ax.legend(fontsize=8, ncol=2)
    ax.tick_params(axis="x", rotation=0)

    # histogram of hourly total
    ax = axes[1, 0]
    ax.hist(hourly["GPU_Demand"], bins=40, color=THEME["accent"], edgecolor="white", alpha=0.9)
    ax.axvline(summ["Mean"], color=THEME["accent3"], lw=2, label=f"均值 {summ['Mean']:.1f}")
    ax.axvline(summ["P95"], color=THEME["accent4"], lw=2, ls="--", label=f"P95 {summ['P95']:.1f}")
    ax.axvline(summ["Max"], color=THEME["accent2"], lw=1.5, ls=":", label=f"峰值 {summ['Max']:.1f}")
    ax.set_title("合计小时 GPU 需求分布")
    ax.set_xlabel("GPU 需求")
    ax.set_ylabel("小时数")
    ax.legend(fontsize=8)

    # text panel
    ax = axes[1, 1]
    ax.axis("off")
    text = (
        f"观测窗：0–2399 h（共 {len(hourly)} 个整点）\n\n"
        f"均值 Mean = {summ['Mean']:.2f}\n"
        f"标准差 Std = {summ['Std']:.2f}\n"
        f"中位数 P50 = {summ['P50']:.2f}\n"
        f"P95 = {summ['P95']:.2f}\n"
        f"峰值 Max = {summ['Max']:.2f}\n"
        f"变异系数 CV = {summ['CV']:.3f}\n"
        f"峰均比 Peak/Mean = {summ['PeakToMean']:.3f}\n\n"
        "解读：小时需求波动显著，\n"
        "预测模型需同时刻画均值水平与\n"
        "尖峰结构；P95 可作为容量预留参考。"
    )
    ax.add_patch(
        FancyBboxPatch((0.05, 0.08), 0.9, 0.84, boxstyle="round,pad=0.02,rounding_size=0.03",
                       transform=ax.transAxes, facecolor="#F8FAFC", edgecolor=THEME["grid"], lw=1.5)
    )
    ax.text(0.1, 0.9, "小时序列统计摘要", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
    ax.text(0.1, 0.78, text, transform=ax.transAxes, fontsize=10.5, va="top", color=THEME["text"], linespacing=1.35)

    fig.suptitle("每小时 GPU 需求：平均、标准差、峰值与 P95", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save(fig, "04_hourly_mean_std_p95_peak.png")


def fig_daily_weekly_cycle(hourly: pd.DataFrame, by_type_hourly: pd.DataFrame):
    apply_theme()
    hod = table_hod_summary(hourly)
    week = table_week_summary(hourly)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4))

    # 24h mean ± std band
    ax = axes[0, 0]
    xx = hod.index.to_numpy()
    ax.fill_between(xx, hod["Mean"] - hod["Std"], hod["Mean"] + hod["Std"], color=THEME["accent"], alpha=0.15, label="均值±标准差")
    ax.plot(xx, hod["Mean"], color=THEME["accent"], lw=2.4, marker="o", ms=4, label="小时均值")
    ax.plot(xx, hod["P95"], color=THEME["accent4"], lw=1.6, ls="--", label="小时 P95")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("一天中的小时")
    ax.set_ylabel("GPU 需求")
    ax.set_title("24 小时日周期（按 Hour-of-Day 聚合）")
    ax.legend(fontsize=8)

    # 24h by type
    ax = axes[0, 1]
    tmp = by_type_hourly.copy()
    tmp["HourOfDay"] = tmp["ArrivalHour"] % 24
    for tau in TASK_TYPES:
        m = tmp[tmp["TaskType"] == tau].groupby("HourOfDay")["GPU_Demand"].mean()
        ax.plot(m.index, m.values, color=TASK_COLORS[tau], lw=2.2, marker="o", ms=3.5, label=TASK_CN[tau])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("一天中的小时")
    ax.set_ylabel("GPU 需求均值")
    ax.set_title("分类型日周期")
    ax.legend(fontsize=8)

    # 168h weekly
    ax = axes[1, 0]
    xx = week.index.to_numpy()
    ax.plot(xx, week["Mean"], color=THEME["accent3"], lw=1.6, label="周内小时均值")
    ax.fill_between(xx, week["Mean"] - week["Std"], week["Mean"] + week["Std"], color=THEME["accent3"], alpha=0.12)
    for d in range(8):
        ax.axvline(d * 24, color=THEME["grid"], lw=1)
    ax.set_xticks([d * 24 + 12 for d in range(7)])
    ax.set_xticklabels(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
    ax.set_xlabel("一周内时刻（按 168 h 折叠）")
    ax.set_ylabel("GPU 需求")
    ax.set_title("168 小时周周期")
    ax.legend(fontsize=8)

    # 周期强度：条件均值方差 / 总方差；并对去季节后残差做对照
    ax = axes[1, 1]
    y = hourly["GPU_Demand"].to_numpy(dtype=float)
    hod_means = hod["Mean"].to_numpy()
    seasonal_24 = hod_means[hourly["ArrivalHour"].to_numpy() % 24]
    week_means = week["Mean"].to_numpy()
    seasonal_168 = week_means[hourly["ArrivalHour"].to_numpy() % 168]
    var_tot = float(np.var(y))
    # STL-style seasonal strength: 1 - Var(y-S)/Var(y-T) ; here T=mean
    strength_24 = 1.0 - float(np.var(y - seasonal_24)) / (var_tot + 1e-12)
    strength_168 = 1.0 - float(np.var(y - seasonal_168)) / (var_tot + 1e-12)
    # 平滑后更易显露周期：Smooth-24 的日剖面峰谷比
    smooth = pd.Series(y).rolling(24, min_periods=1).mean().to_numpy()
    sh = pd.DataFrame({"h": np.arange(len(smooth)) % 24, "v": smooth}).groupby("h")["v"].mean()
    peak_to_trough = float(sh.max() / max(sh.min(), 1e-9))
    raw_ptr = float(hod["Mean"].max() / max(hod["Mean"].min(), 1e-9))

    cats = ["原始序列\n日周期强度", "原始序列\n周周期强度", "日剖面\n峰谷比", "Smooth24\n峰谷比"]
    vals = [max(strength_24, 0) * 100, max(strength_168, 0) * 100, raw_ptr, peak_to_trough]
    cols = [THEME["accent"], THEME["accent5"], THEME["accent4"], THEME["accent3"]]
    bars = ax.bar(cats, vals, color=cols, edgecolor="white", width=0.62)
    ax.set_ylabel("强度(%) 或 比值")
    ax.set_title("周期可识别性：条件剖面显著，原始噪声掩盖 ACF")
    labels_v = [f"{vals[0]:.2f}%", f"{vals[1]:.2f}%", f"{vals[2]:.3f}", f"{vals[3]:.3f}"]
    for b, lab in zip(bars, labels_v):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), lab, ha="center", va="bottom", fontsize=9)
    ax.text(
        0.5,
        -0.22,
        "说明：原始小时序列近似弱相关，日/周规律需经 Hour-of-Day 聚合或平滑后显现",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color=THEME["muted"],
    )

    fig.suptitle("时间结构：24h 日周期与 168h 周周期", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save(fig, "05_daily24_weekly168_cycle.png"), {
        "strength_24": strength_24,
        "strength_168": strength_168,
        "peak_to_trough": raw_ptr,
        "smooth_peak_to_trough": peak_to_trough,
        "hod": hod,
        "week": week,
    }


def fig_imbalance(by_region: pd.DataFrame, hourly_region: pd.DataFrame, imb: dict):
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))

    # share vs uniform
    ax = axes[0]
    x = np.arange(len(REGIONS))
    labels = [REGION_SHORT[r] for r in REGIONS]
    shares = by_region["GPU_HourShare_%"].to_numpy()
    ax.bar(x, shares, color=[REGION_COLORS[r] for r in REGIONS], edgecolor="white", width=0.7)
    ax.axhline(100 / 6, color=THEME["muted"], ls="--", lw=1.3, label="均匀 16.7%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GPU·h 占比 (%)")
    ax.set_title("区域负荷份额 vs 均匀基准")
    ax.legend(fontsize=8)

    # Lorenz curve
    ax = axes[1]
    vals = np.sort(by_region["GPU_Hours_Sum"].to_numpy(dtype=float))
    cum = np.concatenate([[0], np.cumsum(vals) / vals.sum()])
    pop = np.linspace(0, 1, len(cum))
    ax.plot([0, 1], [0, 1], ls="--", color=THEME["muted"], label="绝对均匀")
    ax.plot(pop, cum, color=THEME["accent2"], lw=2.4, marker="o", ms=5, label="Lorenz 曲线")
    ax.fill_between(pop, cum, pop, color=THEME["accent2"], alpha=0.12)
    ax.set_xlabel("区域累计占比")
    ax.set_ylabel("GPU·h 累计占比")
    ax.set_title(f"不均衡 Lorenz（Gini={imb['GPU_Hour_Gini']:.3f}）")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # east-west and top3
    ax = axes[2]
    cats = ["东部 A/B/C", "西部 D/E/F", "Top3 区域"]
    vals = [imb["East_ABC_GPU_HourShare_%"], imb["West_DEF_GPU_HourShare_%"], imb["Top3_GPU_HourShare_%"]]
    cols = [THEME["accent"], THEME["accent4"], THEME["accent2"]]
    bars = ax.bar(cats, vals, color=cols, edgecolor="white", width=0.55)
    ax.set_ylabel("GPU·h 占比 (%)")
    ax.set_title("东西部与头部集中度")
    ax.set_ylim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(
        0.5,
        0.02,
        f"HHI={imb['GPU_Hour_HHI']:.3f}（均匀时≈0.167）",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color=THEME["muted"],
    )

    fig.suptitle("六区域负荷不均衡：训练算力向西部高容量区集聚", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "06_region_load_imbalance.png")


def fig_distributions(w: pd.DataFrame):
    apply_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))

    # GPU_Demand violin/box
    ax = axes[0, 0]
    data = [w.loc[w["TaskType"] == t, "GPU_Demand"].to_numpy() for t in TASK_TYPES]
    parts = ax.violinplot(data, showmeans=True, showmedians=True, widths=0.75)
    for i, b in enumerate(parts["bodies"]):
        b.set_facecolor(TASK_COLORS[TASK_TYPES[i]])
        b.set_alpha(0.55)
        b.set_edgecolor("white")
    for key in ("cbars", "cmins", "cmaxes", "cmeans", "cmedians"):
        if key in parts:
            parts[key].set_color(THEME["text"])
            parts[key].set_linewidth(1.0)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([TASK_CN[t] for t in TASK_TYPES])
    ax.set_ylabel("GPU_Demand")
    ax.set_title("三类任务 GPU_Demand 分布")

    # Duration violin
    ax = axes[0, 1]
    data = [w.loc[w["TaskType"] == t, "EstimatedDuration_min"].to_numpy() for t in TASK_TYPES]
    parts = ax.violinplot(data, showmeans=True, showmedians=True, widths=0.75)
    for i, b in enumerate(parts["bodies"]):
        b.set_facecolor(TASK_COLORS[TASK_TYPES[i]])
        b.set_alpha(0.55)
        b.set_edgecolor("white")
    for key in ("cbars", "cmins", "cmaxes", "cmeans", "cmedians"):
        if key in parts:
            parts[key].set_color(THEME["text"])
            parts[key].set_linewidth(1.0)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([TASK_CN[t] for t in TASK_TYPES])
    ax.set_ylabel("EstimatedDuration (min)")
    ax.set_title("三类任务 Duration 分布")

    # GPU_Demand hist kde-like
    ax = axes[1, 0]
    for t in TASK_TYPES:
        vals = w.loc[w["TaskType"] == t, "GPU_Demand"]
        sns.kdeplot(vals, ax=ax, color=TASK_COLORS[t], lw=2, label=TASK_CN[t], fill=True, alpha=0.15)
    ax.set_xlabel("GPU_Demand")
    ax.set_ylabel("密度")
    ax.set_title("GPU_Demand 核密度")
    ax.legend(fontsize=8)

    # Duration hist
    ax = axes[1, 1]
    for t in TASK_TYPES:
        vals = w.loc[w["TaskType"] == t, "EstimatedDuration_min"]
        sns.kdeplot(vals, ax=ax, color=TASK_COLORS[t], lw=2, label=TASK_CN[t], fill=True, alpha=0.15)
    ax.set_xlabel("EstimatedDuration (min)")
    ax.set_ylabel("密度")
    ax.set_title("Duration 核密度")
    ax.legend(fontsize=8)

    fig.suptitle("任务尺度分布：AI 训练高 GPU、三类时长相近", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save(fig, "07_gpu_duration_distributions.png")


def fig_heatmap_region_hour(hourly_region: pd.DataFrame):
    apply_theme()
    h = hourly_region.copy()
    h["HourOfDay"] = h["ArrivalHour"] % 24
    piv = h.groupby(["SourceRegion", "HourOfDay"])["GPU_Demand"].mean().unstack("HourOfDay").reindex(REGIONS)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    sns.heatmap(
        piv,
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "平均 GPU 需求"},
    )
    ax.set_yticklabels([REGION_SHORT[r] for r in REGIONS], rotation=0)
    ax.set_xlabel("一天中的小时")
    ax.set_ylabel("区域")
    ax.set_title("区域 × 小时平均负荷热力图（刻画空间—日周期耦合）")
    fig.tight_layout()
    return save(fig, "08_region_hour_heatmap.png")


# ---------------------------------------------------------------------------
# Conclusions
# ---------------------------------------------------------------------------

def build_conclusions(
    w: pd.DataFrame,
    by_region: pd.DataFrame,
    by_type: pd.DataFrame,
    hourly_summ: pd.Series,
    hod: pd.DataFrame,
    cycle: dict,
    imb: dict,
) -> dict:
    peak_h = int(hod["Mean"].idxmax())
    trough_h = int(hod["Mean"].idxmin())
    peak_v = float(hod.loc[peak_h, "Mean"])
    trough_v = float(hod.loc[trough_h, "Mean"])

    top_region = by_region["GPU_HourShare_%"].idxmax()
    ai_share = float(by_type.loc["AITraining", "GPU_DemandShare_%"])
    ai_gph = float(by_type.loc["AITraining", "GPU_HourShare_%"])
    s24 = float(cycle["strength_24"])
    s168 = float(cycle["strength_168"])

    conclusions = {
        "n_tasks": int(len(w)),
        "horizon_h": 2400,
        "key_findings": [
            {
                "id": "F1",
                "title": "任务数量均衡，算力需求失衡",
                "text": (
                    f"三类任务数量接近（各约 {100/3:.0f}%），但 AI 训练贡献 GPU 需求 "
                    f"{ai_share:.1f}%、GPU·h {ai_gph:.1f}%，是预测与调度的主导负荷。"
                ),
            },
            {
                "id": "F2",
                "title": "空间负荷高度不均衡",
                "text": (
                    f"D/E/F（西部）合计 GPU·h 占比 {imb['West_DEF_GPU_HourShare_%']:.1f}%，"
                    f"A/B/C（东部）仅 {imb['East_ABC_GPU_HourShare_%']:.1f}%；"
                    f"Gini={imb['GPU_Hour_Gini']:.3f}，HHI={imb['GPU_Hour_HHI']:.3f}，"
                    f"最高份额区域为 {REGION_SHORT[top_region]}（{by_region.loc[top_region, 'GPU_HourShare_%']:.1f}%）。"
                    "后续跨区迁移应主要服务训练任务向高容量区集聚。"
                ),
            },
            {
                "id": "F3",
                "title": "条件日周期清晰，原始序列高噪声",
                "text": (
                    f"按 Hour-of-Day 聚合后，日峰值约在 {peak_h:02d}:00（均值 {peak_v:.1f}），"
                    f"谷值约在 {trough_h:02d}:00（{trough_v:.1f}），峰谷比 {peak_v / max(trough_v, 1e-9):.3f}；"
                    f"周内各日形态高度重复，周末效应弱。"
                    f"但原始小时序列的日/周季节强度仅约 {100*s24:.2f}% / {100*s168:.2f}%（噪声主导），"
                    "故短期预测宜先因果平滑再引入 s=24 季节项，而非直接对尖峰序列定阶。"
                ),
            },
            {
                "id": "F4",
                "title": "小时波动需在预测目标中处理",
                "text": (
                    f"合计小时序列均值 {hourly_summ['Mean']:.1f}、标准差 {hourly_summ['Std']:.1f}、"
                    f"P95 {hourly_summ['P95']:.1f}、峰值 {hourly_summ['Max']:.1f}，"
                    f"CV={hourly_summ['CV']:.3f}，峰均比={hourly_summ['PeakToMean']:.2f}。"
                    "原始尖峰噪声大，宜采用因果平滑（如 Smooth-24）后再做短期预测；"
                    "调度则应回退到真实到达任务，而非平滑预测值。"
                ),
            },
            {
                "id": "F5",
                "title": "类型尺度特征决定约束松紧",
                "text": (
                    f"实时/批量/训练的 GPU 均值分别为 "
                    f"{by_type.loc['RealTimeInference','GPU_Demand_Mean']:.2f} / "
                    f"{by_type.loc['BatchInference','GPU_Demand_Mean']:.2f} / "
                    f"{by_type.loc['AITraining','GPU_Demand_Mean']:.2f}；"
                    f"时长均值分别为 "
                    f"{by_type.loc['RealTimeInference','Duration_Mean_min']:.1f} / "
                    f"{by_type.loc['BatchInference','Duration_Mean_min']:.1f} / "
                    f"{by_type.loc['AITraining','Duration_Mean_min']:.1f} min。"
                    "时长相近而 GPU 需求差一个数量级，说明容量瓶颈由训练任务触发；"
                    "实时任务时延上界最严，调度上应优先本地执行。"
                ),
            },
        ],
        "implications_for_forecast": [
            "按 TaskType 分列建模，避免训练尖峰淹没推理序列",
            "先因果平滑抑制到达噪声，再引入 24h 季节项；168h 作辅助特征即可",
            "评价协议保持 Train/Val/Retrain/Test 滚动一步，防止信息泄露",
            "关注 AI 训练分序列的 RMSE，它贡献合计误差的主要部分",
        ],
        "implications_for_scheduling": [
            "AI 训练是跨区迁移与容量规划的主对象",
            "D/E/F 为训练友好区，A/B/C 以推理本地化为主",
            "日峰值时段（约 03–04 时）需预留更高 GPU 余量（可参考小时 P95≈989）",
            "小问二输入必须是真实到达任务，统计分析结论只作结构先验",
        ],
    }
    return conclusions


def write_conclusion_text(concl: dict) -> str:
    lines = []
    lines.append("【问题1·小问一 统计分析结论】\n")
    lines.append(
        f"基于 workload_trace 全样本（{concl['n_tasks']} 条任务，0–{concl['horizon_h']-1} h），"
        "从区域结构、任务类型、小时波动、日/周周期、空间不均衡与尺度分布六个方面完成统计分析，主要结论如下。\n"
    )
    for f in concl["key_findings"]:
        lines.append(f"{f['id']} {f['title']}。{f['text']}\n")
    lines.append("\n对短期预测的启示：\n")
    for i, s in enumerate(concl["implications_for_forecast"], 1):
        lines.append(f"（{i}）{s}；")
    lines.append("\n\n对基础调度的启示：\n")
    for i, s in enumerate(concl["implications_for_scheduling"], 1):
        lines.append(f"（{i}）{s}；")
    lines.append(
        "\n\n上述统计规律为后续 SARIMA/机器学习短期预测的特征设计与模型定阶提供依据，"
        "并为小问二调度中的区域偏好、迁移对象与峰值预留提供可解释先验。"
    )
    return "".join(lines)


def main():
    print("=" * 72)
    print("Q1 小问一 · 统计分析与可视化（重做）")
    print("=" * 72)

    data = load_all(DATA_DIR)
    w = prepare_workload(data["workload"])
    hourly = build_hourly_total(w)
    by_type_hourly = build_hourly_by_type(w)
    hourly_region = build_hourly_by_region(w)

    by_region = table_by_region(w)
    by_type = table_by_type(w)
    by_rt = table_region_type(w)
    hourly_summ = table_hourly_summary(hourly)
    hod = table_hod_summary(hourly)

    # type-wise hourly summary table
    type_hour_rows = []
    for tau in TASK_TYPES:
        s = table_hourly_summary(by_type_hourly[by_type_hourly["TaskType"] == tau])
        type_hour_rows.append({"TaskType": tau, "TaskCN": TASK_CN[tau], **s.to_dict()})
    type_hour_df = pd.DataFrame(type_hour_rows)

    imb = table_imbalance(by_region, hourly_region)

    # save tables
    by_region.to_csv(OUT_RES / "01_by_region.csv", encoding="utf-8-sig")
    by_type.to_csv(OUT_RES / "02_by_type.csv", encoding="utf-8-sig")
    by_rt.to_csv(OUT_RES / "03_by_region_type.csv", index=False, encoding="utf-8-sig")
    hourly_summ.to_frame("Value").to_csv(OUT_RES / "04_hourly_summary_total.csv", encoding="utf-8-sig")
    type_hour_df.to_csv(OUT_RES / "05_hourly_summary_by_type.csv", index=False, encoding="utf-8-sig")
    hod.to_csv(OUT_RES / "06_hour_of_day_stats.csv", encoding="utf-8-sig")
    table_week_summary(hourly).to_csv(OUT_RES / "07_week_hour_stats.csv", encoding="utf-8-sig")
    with open(OUT_RES / "08_imbalance_metrics.json", "w", encoding="utf-8") as f:
        json.dump(imb, f, ensure_ascii=False, indent=2)
    hourly.to_csv(OUT_RES / "09_hourly_total.csv", index=False, encoding="utf-8-sig")
    print("[1/2] tables saved ->", OUT_RES.relative_to(ROOT))

    # figures
    print("[2/2] plotting ...")
    fig_region_overview(by_region)
    fig_type_diff(by_type)
    fig_region_type_stacked(by_rt)
    fig_hourly_stats(hourly, by_type_hourly)
    _, cycle_meta = fig_daily_weekly_cycle(hourly, by_type_hourly)
    fig_imbalance(by_region, hourly_region, imb)
    fig_distributions(w)
    fig_heatmap_region_hour(hourly_region)

    concl = build_conclusions(
        w,
        by_region,
        by_type,
        hourly_summ,
        cycle_meta["hod"],
        cycle_meta,
        imb,
    )
    with open(OUT_RES / "10_conclusions.json", "w", encoding="utf-8") as f:
        json.dump(concl, f, ensure_ascii=False, indent=2)
    text = write_conclusion_text(concl)
    (OUT_RES / "10_conclusions.txt").write_text(text, encoding="utf-8")

    # also mirror key tables to results root for compatibility
    by_region.to_csv(OUT_RES / "q1_stats_by_region.csv", encoding="utf-8-sig")
    by_type.to_csv(OUT_RES / "q1_stats_by_type.csv", encoding="utf-8-sig")
    by_rt.to_csv(OUT_RES / "q1_stats_by_region_type.csv", index=False, encoding="utf-8-sig")

    print("=" * 72)
    print(text)
    print("=" * 72)
    print("Figures:", OUT_FIG)
    print("Results:", OUT_RES)


if __name__ == "__main__":
    main()
