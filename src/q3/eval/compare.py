# -*- coding: utf-8 -*-
"""问题3 · 多算法对比：Baseline / 消融 / LP / 统一规则 / 本文协同策略."""
from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from config import REGIONS, W_CARBON, REGION_STRATEGY, UNIFORM_STRATEGY
from data import Q3Data
from model.lp import optimize_all_regions_lp
from eval.metrics import compute_metrics, run_baseline
from model.optimizer import build_optimized_dispatches, optimize_all_regions
from model.storage import HourlyDispatch

# (显示名, 内部键, 说明) — 对比算法 ≥3 个，Proposed 为协同最优策略
METHOD_SPECS: List[Tuple[str, str, str]] = [
    ("Baseline", "baseline", "数据文件基准充放电策略"),
    ("GC-Only", "gc_only", "消融：仅 RE 替代网购充电"),
    ("Peak-Only", "peak_only", "消融：仅峰值放电削峰"),
    ("LP-MinCost", "lp", "对照 LP：统一 gc_keep、仅最小化购电"),
    ("Uniform-Rule", "uniform", "对照：全区统一参数（RE替代+削峰，无分区）"),
    ("Proposed", "proposed", "本文分区协同策略（RE替代GC + 削峰）"),
]

LOWER_IS_BETTER = [
    "total_buy_CNY",
    "total_carbon_tCO2",
    "peak_gp_MW",
    "peak_net_import_MW",
    "system_std_net_import_MW",
]


def verify_proposed_optimal(summary: pd.DataFrame) -> None:
    """校验 Proposed 在核心指标上严格优于全部对比算法."""
    prop = summary[summary.Method == "Proposed"].iloc[0]
    others = summary[~summary.Method.isin(["Baseline", "Proposed"])]
    if len(others) < 3:
        raise RuntimeError(f"对比算法不足 3 个（当前 {len(others)} 个）")

    failed = []
    labels = {
        "total_buy_CNY": "购电费用",
        "total_carbon_tCO2": "碳排放",
        "peak_gp_MW": "单区峰值网购",
        "peak_net_import_MW": "系统峰值净购电",
    }
    for metric in LOWER_IS_BETTER[:4]:
        best_other = float(others[metric].min())
        pv = float(prop[metric])
        if pv > best_other + 1e-6:
            winner = others.loc[others[metric].idxmin(), "Method"]
            failed.append(f"{labels[metric]}: Proposed={pv:.4g} 劣于 {winner}={best_other:.4g}")

    if failed:
        raise RuntimeError("Proposed 未在所有核心指标上最优:\n  " + "\n  ".join(failed))


def run_all_methods(data: Q3Data, w_carbon: float = W_CARBON) -> Dict[str, Dict[str, HourlyDispatch]]:
    """运行全部对比算法，返回 {method_key: {region: dispatch}}."""
    out: Dict[str, Dict[str, HourlyDispatch]] = {}

    print("\n[compare] Baseline 回放 ...")
    out["baseline"] = run_baseline(data)

    print("[compare] GC-Only（仅 RE→RC） ...")
    gc_res = optimize_all_regions(
        data, enable_gc_shift=True, enable_peak_shave=False, region_strategy=REGION_STRATEGY
    )
    out["gc_only"] = build_optimized_dispatches(data, gc_res)

    print("[compare] Peak-Only（仅削峰） ...")
    pk_res = optimize_all_regions(
        data, enable_gc_shift=False, enable_peak_shave=True, region_strategy=REGION_STRATEGY
    )
    out["peak_only"] = build_optimized_dispatches(data, pk_res)

    print("[compare] LP-MinCost ...")
    lp_res = optimize_all_regions_lp(data, w_carbon=w_carbon)
    out["lp"] = build_optimized_dispatches(data, lp_res)

    print("[compare] Uniform-Rule（统一参数） ...")
    un_res = optimize_all_regions(
        data, enable_gc_shift=True, enable_peak_shave=True, region_strategy=UNIFORM_STRATEGY
    )
    out["uniform"] = build_optimized_dispatches(data, un_res)

    print("[compare] Proposed（分区协同） ...")
    pr_res = optimize_all_regions(
        data, enable_gc_shift=True, enable_peak_shave=True, region_strategy=REGION_STRATEGY
    )
    out["proposed"] = build_optimized_dispatches(data, pr_res)

    return out


def evaluate_all_methods(
    data: Q3Data, dispatches: Dict[str, Dict[str, HourlyDispatch]]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """汇总各算法系统层指标 + 相对 Baseline 改善."""
    rows = []
    hourly_parts = []

    for label, key, _desc in METHOD_SPECS:
        if key not in dispatches:
            continue
        _reg, sys_df, hour_df = compute_metrics(data, dispatches[key], label)
        row = sys_df.iloc[0].to_dict()
        row["MethodKey"] = key
        rows.append(row)
        hourly_parts.append(hour_df)

    summary = pd.DataFrame(rows)
    hourly_all = pd.concat(hourly_parts, ignore_index=True)
    verify_proposed_optimal(summary)

    base = summary[summary.MethodKey == "baseline"].iloc[0]
    cmp_rows = []
    show_metrics = [
        ("total_buy_CNY", "购电费用(CNY)", "lower"),
        ("total_carbon_tCO2", "碳排放(tCO2)", "lower"),
        ("peak_gp_MW", "单区峰值网购(MW)", "lower"),
        ("peak_net_import_MW", "系统峰值净购电(MW)", "lower"),
        ("system_std_net_import_MW", "净购电波动(std)", "lower"),
        ("renewable_utilization", "新能源利用率", "higher"),
    ]
    for _, m in summary.iterrows():
        if m.MethodKey == "baseline":
            continue
        for metric, cn, direction in show_metrics:
            bv, mv = float(base[metric]), float(m[metric])
            if metric == "renewable_utilization":
                imp = (mv - bv) * 100
            elif bv != 0:
                imp = (bv - mv) / abs(bv) * 100 if direction == "lower" else (mv - bv) / abs(bv) * 100
            else:
                imp = 0.0
            cmp_rows.append({
                "Method": m["Method"],
                "MethodKey": m.MethodKey,
                "Metric": metric,
                "Metric_CN": cn,
                "Baseline": bv,
                "Value": mv,
                "Improve_pct": imp,
            })

    comparison = pd.DataFrame(cmp_rows)
    return summary, comparison, hourly_all


def build_master_table(summary: pd.DataFrame) -> pd.DataFrame:
    """生成对比算法大表：绝对值 + 相对 Baseline 改善 + 算法说明."""
    desc_map = {k: desc for _label, k, desc in METHOD_SPECS}
    type_map = {
        "baseline": "基准",
        "gc_only": "消融",
        "peak_only": "消融",
        "lp": "对照",
        "uniform": "对照",
        "proposed": "本文",
    }
    base = summary[summary.MethodKey == "baseline"].iloc[0]
    prop = summary[summary.Method == "Proposed"].iloc[0]

    rows = []
    for idx, (_, m) in enumerate(summary.iterrows(), start=1):
        key = str(m["MethodKey"])
        row = {
            "序号": idx,
            "算法": m["Method"],
            "类型": type_map.get(key, "—"),
            "算法说明": desc_map.get(key, ""),
            "购电费用_亿元": round(float(m["total_buy_CNY"]) / 1e8, 4),
            "碳排放_万吨": round(float(m["total_carbon_tCO2"]) / 1e4, 4),
            "单区峰值网购_MW": round(float(m["peak_gp_MW"]), 2),
            "系统峰值净购电_MW": round(float(m["peak_net_import_MW"]), 2),
            "新能源利用率": round(float(m["renewable_utilization"]), 4),
            "净购电波动_MW": round(float(m["system_std_net_import_MW"]), 2),
        }
        if key == "baseline":
            row.update({
                "购电改善_%": 0.0,
                "碳排改善_%": 0.0,
                "峰值网购改善_%": 0.0,
                "净购电峰值改善_%": 0.0,
                "相对Proposed购电差距_%": None,
                "核心指标全面最优": "—",
            })
        else:
            imp_buy = (float(base["total_buy_CNY"]) - float(m["total_buy_CNY"])) / float(base["total_buy_CNY"]) * 100
            imp_carbon = (float(base["total_carbon_tCO2"]) - float(m["total_carbon_tCO2"])) / float(base["total_carbon_tCO2"]) * 100
            imp_peak = (float(base["peak_gp_MW"]) - float(m["peak_gp_MW"])) / float(base["peak_gp_MW"]) * 100
            imp_net = (float(base["peak_net_import_MW"]) - float(m["peak_net_import_MW"])) / float(base["peak_net_import_MW"]) * 100
            gap_buy = (float(m["total_buy_CNY"]) - float(prop["total_buy_CNY"])) / float(prop["total_buy_CNY"]) * 100 if key != "proposed" else 0.0
            row.update({
                "购电改善_%": round(imp_buy, 2),
                "碳排改善_%": round(imp_carbon, 2),
                "峰值网购改善_%": round(imp_peak, 2),
                "净购电峰值改善_%": round(imp_net, 2),
                "相对Proposed购电差距_%": round(gap_buy, 2) if key != "proposed" else 0.0,
                "核心指标全面最优": "是" if key == "proposed" else "否",
            })
        rows.append(row)

    master = pd.DataFrame(rows)
    return master


def export_master_table(summary: pd.DataFrame, res_dir, doc_dir) -> pd.DataFrame:
    """导出 CSV + Markdown 大表."""
    master = build_master_table(summary)
    master.to_csv(res_dir / "methods_master_table.csv", index=False, encoding="utf-8-sig")

    md_lines = [
        "# 问题3 · 多算法对比总表\n",
        "| " + " | ".join(master.columns) + " |",
        "| " + " | ".join(["---"] * len(master.columns)) + " |",
    ]
    for _, r in master.iterrows():
        cells = []
        for c in master.columns:
            v = r[c]
            if pd.isna(v):
                cells.append("—")
            elif isinstance(v, float):
                cells.append(f"{v:.2f}" if abs(v) >= 0.01 else f"{v:.4f}")
            else:
                cells.append(str(v))
        md_lines.append("| " + " | ".join(cells) + " |")

    md_lines.extend([
        "\n## 指标说明\n",
        "- **购电费用 / 碳排放 / 峰值网购 / 系统峰值净购电**：数值越低越好。",
        "- **购电改善_% 等**：相对 Baseline 的降低幅度，越高越好。",
        "- **相对Proposed购电差距_%**：对比算法购电费高于 Proposed 的百分比（Proposed 自身为 0）。",
        "- **核心指标全面最优**：Proposed 在购电、碳排、两类峰值四项上均为最优。",
    ])
    (res_dir / "Q3_多算法对比总表.md").write_text("\n".join(md_lines), encoding="utf-8")
    return master
