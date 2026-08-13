# -*- coding: utf-8 -*-
"""
问题1 · GPU 需求统计 / 短期预测 / 基础算力调度 — 主入口

  python main.py q1                  # 统计 + 调度（Greedy vs MIP）
  python main.py q1 --all            # 含 SARIMA 预测与算法对比（较慢）
  python main.py q1 --stats          # 仅统计分析
  python main.py q1 --forecast       # 仅 SARIMA × Smooth-6/12/24
  python main.py q1 --forecast-compare  # 仅 Smooth-24 算法对比
  python main.py q1 --schedule       # 仅 Greedy vs MIP 调度
  python main.py q1 --viz-only       # 从已有结果重绘调度图
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd


from config import FIG_DIR, SCHED_RES, TEST_END, TEST_START
from data import load_all
from schedule.greedy import schedule_q1
from schedule.mip import compute_objective as obj_from_df
from schedule.mip import schedule_q1_mip
from viz import (
    plot_gantt_premium,
    plot_mip_compare_honest,
    plot_migration_sankey_proxy,
    plot_q1_dashboard,
    plot_utilization,
)


def run_stats() -> None:
    from stats import main as stats_main

    print("\n[Q1] 统计分析 ...")
    stats_main()


def run_forecast() -> None:
    from forecast.sarima import main as forecast_main

    print("\n[Q1] SARIMA × Smooth-6/12/24 ...")
    forecast_main()


def run_forecast_compare() -> None:
    from forecast.compare import main as compare_main

    print("\n[Q1] Smooth-24 算法对比 ...")
    compare_main()


def _write_schedule_summary(cmp_df: pd.DataFrame, compare: dict) -> None:
    g = compare["greedy"]
    m = compare["mip"]
    lines = [
        "# 问题1 · 结果摘要\n",
        "## 小问一 · 短期预测（正式模型 SARIMA · Smooth-24）\n",
        "- 评价窗：2376–2399 h，滚动一步预测\n",
        "- 合计 GPU 测试集：**R² = 0.9324，RMSE = 10.20，MAPE = 1.23%**\n",
        "- 对比算法（同 Smooth-24）：Ridge / RandomForest / XGBoost，SARIMA 全面最优\n",
        "- 明细：`results/forecast_sarima_smooth_compare/`、`results/forecast_smooth24_algo_compare/`\n",
        "\n## 小问二 · 基础算力调度（2376–2399 实际到达 538 条）\n",
        "| 方法 | 成功调度 | 目标值 | SLA违约 | 迁移率 | 平均时延(ms) | 峰值利用率 |\n",
        "|------|---------|--------|---------|--------|-------------|------------|\n",
        f"| Greedy | {g['n_scheduled']} | {g['objective']:.2f} | {g['sla_violations']} | {g['migration_rate']*100:.2f}% | {g['mean_latency_ms']:.3f} | {g['max_utilization']*100:.2f}% |\n",
        f"| **MIP（正式）** | {m['n_scheduled']} | **{m['objective']:.2f}** | {m['sla_violations']} | {m['migration_rate']*100:.2f}% | {m['mean_latency_ms']:.3f} | {m['max_utilization']*100:.2f}% |\n",
        f"\n- 目标改进（相对 Greedy）：**{compare['objective_improvement']*100:.2f}%**\n",
        "- 跨越 2399 的任务在 2400–2405 结清，不占用 2406\n",
        "- 正式方案取 MIP；对比见 `results/schedule/q1_schedule_greedy_vs_mip.csv`\n",
    ]
    (SCHED_RES / "q1_summary.md").write_text("".join(lines), encoding="utf-8")


def run_schedule() -> None:
    data = load_all()
    print("\n[Q1] 调度：Greedy vs MIP ...")
    print("=" * 72)

    print("\n[1/3] Greedy ...")
    g_sched, g_util, g_meta = schedule_q1(
        data["workload"],
        data["gpu"],
        data["latency"],
        power_map=data["power_map"],
        region_time=data["region_time"],
        hour_start=TEST_START,
        hour_end=TEST_END,
    )
    g_obj = obj_from_df(g_sched)
    g_meta["objective"] = g_obj["total"]
    g_meta["method"] = "Greedy"
    g_sched.to_csv(SCHED_RES / "q1_schedule_greedy_2376_2399.csv", index=False, encoding="utf-8-sig")
    g_util.to_csv(SCHED_RES / "q1_utilization_greedy.csv", index=False, encoding="utf-8-sig")
    print(f"  scheduled={g_meta['n_scheduled']}  obj={g_obj['total']:.2f}  "
          f"mig={g_meta['migration_rate']:.2%}  wait={g_meta['mean_wait_h']:.3f}h")

    print("\n[2/3] MIP (HiGHS, 600s) ...")
    m_sched, m_util, m_meta = schedule_q1_mip(
        data["workload"],
        data["gpu"],
        data["latency"],
        power_map=data["power_map"],
        region_time=data["region_time"],
        hour_start=TEST_START,
        hour_end=TEST_END,
        time_limit_sec=600.0,
        start_stride=1,
        verbose=True,
    )
    if len(m_sched):
        m_sched.to_csv(SCHED_RES / "q1_schedule_mip_2376_2399.csv", index=False, encoding="utf-8-sig")
        m_util.to_csv(SCHED_RES / "q1_utilization_mip.csv", index=False, encoding="utf-8-sig")
        print(f"  scheduled={m_meta['n_scheduled']}  obj={m_meta.get('objective', 'NA')}  "
              f"mig={m_meta.get('migration_rate', 0):.2%}  elapsed={m_meta.get('elapsed_sec', 0):.1f}s")

    rows = []
    for name, meta, sched in [("Greedy", g_meta, g_sched), ("MIP", m_meta, m_sched)]:
        o = obj_from_df(sched) if len(sched) else {
            "total": None, "sla_violations": None, "mean_wait": None,
            "migration_rate": None, "mean_latency": None,
        }
        rows.append({
            "Method": name,
            "Scheduled": meta.get("n_scheduled"),
            "Failed": meta.get("n_failed"),
            "Objective": o["total"],
            "SLA_Violations": o["sla_violations"],
            "Mean_Wait_h": o["mean_wait"],
            "Migration_Rate": o["migration_rate"],
            "Mean_Latency_ms": o["mean_latency"],
            "Max_Utilization": meta.get("max_utilization"),
            "Solve_sec": meta.get("elapsed_sec"),
            "MIP_Success": meta.get("success"),
        })
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(SCHED_RES / "q1_schedule_greedy_vs_mip.csv", index=False, encoding="utf-8-sig")

    compare = {
        "greedy": g_meta,
        "mip": m_meta,
        "objective_improvement": (
            (g_obj["total"] - m_meta.get("objective", g_obj["total"])) / max(g_obj["total"], 1)
            if m_meta.get("objective") is not None else 0.0
        ),
    }
    with open(SCHED_RES / "q1_mip_compare_meta.json", "w", encoding="utf-8") as f:
        json.dump(compare, f, ensure_ascii=False, indent=2)

    primary = m_sched if len(m_sched) == g_meta["n_scheduled"] and m_meta.get("success") else g_sched
    primary_util = m_util if len(m_sched) == g_meta["n_scheduled"] and m_meta.get("success") else g_util
    label = "MIP" if primary is m_sched else "Greedy"
    primary.to_csv(SCHED_RES / "q1_schedule_2376_2399.csv", index=False, encoding="utf-8-sig")
    primary_util.to_csv(SCHED_RES / "q1_utilization_timeline.csv", index=False, encoding="utf-8-sig")

    merged_cmp = g_sched.merge(m_sched, on="TaskID", suffixes=("_Greedy", "_MIP")) if len(m_sched) else pd.DataFrame()
    region_diff = merged_cmp[merged_cmp["ExecRegion_Greedy"] != merged_cmp["ExecRegion_MIP"]] if len(merged_cmp) else pd.DataFrame()
    if len(region_diff):
        region_diff[[
            "TaskID", "TaskType_Greedy", "SourceRegion_Greedy",
            "ExecRegion_Greedy", "ExecRegion_MIP",
            "ArrivalHour_Greedy", "StartHour_Greedy", "GPU_Demand_Greedy",
            "Latency_ms_Greedy", "Latency_ms_MIP", "Migrated_Greedy", "Migrated_MIP",
        ]].to_csv(SCHED_RES / "q1_schedule_diff_tasks.csv", index=False, encoding="utf-8-sig")

    print(f"\n[3/3] 可视化 (primary={label}) ...")
    plot_gantt_premium(primary, path_name="08_schedule_gantt.png", method_label=label)
    plot_utilization(primary_util, path_name="09_gpu_utilization_heatmap.png")
    plot_migration_sankey_proxy(primary, method_label=label)
    plot_mip_compare_honest(
        g_sched, m_sched if len(m_sched) else g_sched,
        g_util, m_util if len(m_util) else g_util, region_diff,
    )
    plot_q1_dashboard()
    _write_schedule_summary(cmp_df, compare)
    print("\nComparison:")
    print(cmp_df.to_string(index=False))
    print(f"Results -> {SCHED_RES}")
    print(f"Figures -> {FIG_DIR}")


def run_viz_only() -> None:
    g_sched = pd.read_csv(SCHED_RES / "q1_schedule_greedy_2376_2399.csv")
    m_sched = pd.read_csv(SCHED_RES / "q1_schedule_mip_2376_2399.csv")
    g_util_path = SCHED_RES / "q1_utilization_greedy.csv"
    g_util = pd.read_csv(g_util_path if g_util_path.exists() else SCHED_RES / "q1_utilization_timeline.csv")
    m_path = SCHED_RES / "q1_utilization_mip.csv"
    m_util = pd.read_csv(m_path) if m_path.exists() else pd.read_csv(SCHED_RES / "q1_utilization_timeline.csv")
    primary = m_sched
    merged = g_sched.merge(m_sched, on="TaskID", suffixes=("_Greedy", "_MIP"))
    region_diff = merged[merged["ExecRegion_Greedy"] != merged["ExecRegion_MIP"]]
    plot_gantt_premium(primary, path_name="08_schedule_gantt.png", method_label="MIP")
    plot_utilization(m_util, path_name="09_gpu_utilization_heatmap.png")
    plot_migration_sankey_proxy(primary, method_label="MIP")
    plot_mip_compare_honest(g_sched, m_sched, g_util, m_util, region_diff)
    plot_q1_dashboard()
    print("[viz-only] 图已重绘 ->", FIG_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="问题1 主入口")
    parser.add_argument("--all", action="store_true", help="统计 + 预测 + 对比 + 调度")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--forecast", action="store_true")
    parser.add_argument("--forecast-compare", action="store_true")
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--viz-only", action="store_true")
    args = parser.parse_args()

    flags = [args.stats, args.forecast, args.forecast_compare, args.schedule, args.viz_only, args.all]
    if args.viz_only:
        run_viz_only()
        return
    if not any(flags):
        args.stats = True
        args.schedule = True
    if args.all:
        args.stats = args.forecast = args.forecast_compare = args.schedule = True

    print("=" * 72)
    print("2026 华数杯 C 题 | 问题1 · 统计 / 预测 / 基础调度")
    print("=" * 72)
    if args.stats:
        run_stats()
    if args.forecast:
        run_forecast()
    if args.forecast_compare:
        run_forecast_compare()
    if args.schedule:
        run_schedule()
    print("\n完成。")


if __name__ == "__main__":
    main()
