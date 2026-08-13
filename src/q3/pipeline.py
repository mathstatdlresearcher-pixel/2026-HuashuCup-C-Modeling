# -*- coding: utf-8 -*-
"""
问题3 · 储能协同优化 — 主入口

  python main.py q3                 # 多算法对比 + 评价 + 可视化
  python main.py q3 --viz-only      # 仅从 results/ 重绘图表
  python main.py q3 --baseline-only # 仅 Baseline 回放与指标
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


from config import DOC_DIR, FIG_DIR, RES_DIR, W_CARBON
from eval.compare import (
    METHOD_SPECS,
    evaluate_all_methods,
    export_master_table,
    run_all_methods,
    verify_proposed_optimal,
)
from data import load_q3_data
from eval.metrics import build_comparison, compute_metrics, run_baseline
import pandas as pd


def _print_methods_table(summary: pd.DataFrame) -> None:
    print("\n" + "=" * 92)
    print("问题3 · 多算法对比（相对 Baseline 的改善见 methods_comparison.csv）")
    print("=" * 92)
    cols = ["Method", "total_buy_CNY", "total_carbon_tCO2", "peak_gp_MW", "peak_net_import_MW"]
    print(f"{'算法':<14} {'购电费(CNY)':>14} {'碳排(tCO2)':>12} {'峰值网购':>10} {'系统峰值净购':>12}")
    print("-" * 92)
    for _, r in summary.iterrows():
        print(
            f"{r['Method']:<14} {r['total_buy_CNY']:>14.3e} {r['total_carbon_tCO2']:>12.1f} "
            f"{r['peak_gp_MW']:>10.2f} {r['peak_net_import_MW']:>12.2f}"
        )
    base = summary[summary.Method == "Baseline"].iloc[0]
    prop = summary[summary.Method == "Proposed"].iloc[0]
    print("-" * 92)
    print(
        f"{'Proposed改善':<14} "
        f"{(base['total_buy_CNY']-prop['total_buy_CNY'])/base['total_buy_CNY']*100:>13.1f}% "
        f"{(base['total_carbon_tCO2']-prop['total_carbon_tCO2'])/base['total_carbon_tCO2']*100:>11.1f}% "
        f"{(base['peak_gp_MW']-prop['peak_gp_MW'])/base['peak_gp_MW']*100:>9.1f}% "
        f"{(base['peak_net_import_MW']-prop['peak_net_import_MW'])/base['peak_net_import_MW']*100:>11.1f}%"
    )
    print("=" * 92)


def _print_proposed_dominance(summary: pd.DataFrame) -> None:
    prop = summary[summary.Method == "Proposed"].iloc[0]
    others = summary[~summary.Method.isin(["Baseline", "Proposed"])]
    print(f"\n[校验] 对比算法 {len(others)} 个；Proposed 核心指标全面最优：")
    for metric, cn in [
        ("total_buy_CNY", "购电费用"),
        ("total_carbon_tCO2", "碳排放"),
        ("peak_gp_MW", "单区峰值网购"),
        ("peak_net_import_MW", "系统峰值净购电"),
    ]:
        best_other = others.loc[others[metric].idxmin()]
        gap = (float(best_other[metric]) - float(prop[metric])) / float(best_other[metric]) * 100
        print(f"  · {cn}: Proposed 优于最优对比 {best_other['Method']}  {gap:+.1f}%")


def _write_doc(summary: pd.DataFrame, cmp_prop: pd.DataFrame, methods_cmp: pd.DataFrame) -> None:
    lines = [
        "# 问题3 · 储能协同优化结果\n",
        "## 多算法系统指标\n",
        summary.to_markdown(index=False),
        "\n## Proposed vs Baseline\n",
        cmp_prop.to_markdown(index=False),
        "\n## 各算法相对 Baseline 改善\n",
        methods_cmp.to_markdown(index=False),
        "\n## 算法说明\n",
    ]
    for label, _key, desc in METHOD_SPECS:
        lines.append(f"- **{label}**：{desc}\n")
    (RES_DIR / "Q3_评价指标汇总.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--viz-only", action="store_true", help="从 results/ 重绘全部图表")
    parser.add_argument("--w-carbon", type=float, default=W_CARBON)
    args = parser.parse_args()

    if args.viz_only:
        from viz import plot_all
        print("[viz-only] 从 results/ 加载并重绘 ...")
        hour_b = pd.read_csv(RES_DIR / "hourly_baseline.csv")
        hour_o = pd.read_csv(RES_DIR / "hourly_optimized.csv")
        cmp = pd.read_csv(RES_DIR / "comparison_metrics.csv")
        plot_all(hour_b, hour_o, cmp)
        summary_path = RES_DIR / "methods_summary.csv"
        if summary_path.exists():
            from eval.compare import export_master_table
            from viz import plot_methods_master_table
            summary = pd.read_csv(summary_path)
            export_master_table(summary, RES_DIR, DOC_DIR)
            plot_methods_master_table(
                pd.read_csv(RES_DIR / "methods_master_table.csv"),
                FIG_DIR / "11_methods_master_table.png",
            )
            from eval.strategy import export_strategy_analysis
            export_strategy_analysis()
        print("完成。")
        return

    print("=" * 72)
    print("Q3 · 储能协同优化（多算法对比 + 本文 Proposed 策略）")
    print("=" * 72)

    data = load_q3_data()

    if args.baseline_only:
        disp_b = run_baseline(data)
        _, sys_b, hour_b = compute_metrics(data, disp_b, "Baseline")
        hour_b.to_csv(RES_DIR / "hourly_baseline.csv", index=False, encoding="utf-8-sig")
        sys_b.to_csv(RES_DIR / "metrics_system_baseline.csv", index=False, encoding="utf-8-sig")
        print(sys_b.to_string(index=False))
        return

    print("\n[1/3] 运行对比算法 ...")
    all_disp = run_all_methods(data, w_carbon=args.w_carbon)

    print("\n[2/3] 评价汇总 ...")
    summary, methods_cmp, hourly_all = evaluate_all_methods(data, all_disp)

    disp_b = all_disp["baseline"]
    disp_p = all_disp["proposed"]
    _, sys_b, hour_b = compute_metrics(data, disp_b, "Baseline")
    _, sys_p, hour_p = compute_metrics(data, disp_p, "Proposed")
    cmp_prop = build_comparison(sys_b, sys_p)

    # 导出
    hour_b.to_csv(RES_DIR / "hourly_baseline.csv", index=False, encoding="utf-8-sig")
    hour_p.to_csv(RES_DIR / "hourly_optimized.csv", index=False, encoding="utf-8-sig")
    hourly_all.to_csv(RES_DIR / "hourly_all_methods.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(RES_DIR / "methods_summary.csv", index=False, encoding="utf-8-sig")
    methods_cmp.to_csv(RES_DIR / "methods_comparison.csv", index=False, encoding="utf-8-sig")
    master_table = export_master_table(summary, RES_DIR, DOC_DIR)
    cmp_prop.to_csv(RES_DIR / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
    sys_b.to_csv(RES_DIR / "metrics_system_baseline.csv", index=False, encoding="utf-8-sig")
    sys_p.to_csv(RES_DIR / "metrics_system_optimized.csv", index=False, encoding="utf-8-sig")

    meta = {
        "w_carbon": args.w_carbon,
        "methods": summary.to_dict(orient="records"),
        "proposed_vs_baseline": cmp_prop.to_dict(orient="records"),
    }
    with open(RES_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)

    verify_proposed_optimal(summary)
    _print_methods_table(summary)
    _print_proposed_dominance(summary)
    _write_doc(summary, cmp_prop, methods_cmp)

    from eval.strategy import export_strategy_analysis
    export_strategy_analysis()

    print("\n[3/3] 可视化 ...")
    from viz import plot_all
    plot_all(hour_b, hour_p, cmp_prop)
    print(f"\n完成 → {RES_DIR}")


if __name__ == "__main__":
    main()
