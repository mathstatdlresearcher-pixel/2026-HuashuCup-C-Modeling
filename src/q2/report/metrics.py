# -*- coding: utf-8 -*-
"""
问题2 · 评价指标汇总

用法:
  python metrics_report.py              # 从 results/ 已有调度结果生成指标
  python metrics_report.py --recompute  # 重新加载 schedule 并调用 evaluate_system
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


from config import REGIONS, RES_DIR, SETTLEMENT, TASK_CN, TASK_TYPES
from model.objectives import Weights, _minmax

METHODS = [
    ("Baseline", "baseline"),
    ("CarbonAware", "carbon"),
]

# 控制台直接展示的核心指标（行=指标，列=方法）
DISPLAY_METRICS = [
    ("schedule_success_rate", "调度成功率", "{:.2%}"),
    ("sla_violation_rate", "SLA违约率", "{:.2%}"),
    ("balance_feasible", "能量平衡可行", "{}"),
    ("settlement_feasible", "2405前结清", "{}"),
    ("F1_cost_CNY", "系统购电(CNY)", "{:.2e}"),
    ("F1_sell_CNY", "系统售电(CNY)", "{:.2e}"),
    ("F2_carbon_tCO2", "系统碳排(tCO2)", "{:.2f}"),
    ("F4_curtail_MWh", "系统弃电(MWh)", "{:.0f}"),
    ("renewable_utilization", "新能源利用率", "{:.2%}"),
    ("AI_attr_cost_CNY", "AI购电归因(CNY)", "{:.2e}"),
    ("AI_attr_sell_CNY", "AI售电归因(CNY)", "{:.2e}"),
    ("AI_attr_carbon_tCO2", "AI碳排归因(tCO2)", "{:.2f}"),
    ("AI_attr_usedRE_MWh", "AI消纳(MWh)", "{:.0f}"),
    ("mean_latency_ms", "平均时延(ms)", "{:.3f}"),
    ("mean_wait_h", "平均等待(h)", "{:.3f}"),
    ("migration_rate", "迁移率", "{:.2%}"),
    ("n_migrations", "迁移次数", "{:.0f}"),
    ("n_failed", "失败任务数", "{:.0f}"),
    ("topsis_closeness", "TOPSIS贴近度", "{:.4f}"),
    ("topsis_rank", "TOPSIS排名", "{:.0f}"),
]

METRIC_CN = {
    "schedule_success_rate": "调度成功率",
    "sla_violation_rate": "SLA违约率",
    "balance_feasible": "能量平衡可行",
    "settlement_feasible": "2405前结清",
    "F1_cost_CNY": "系统购电成本(CNY)",
    "F1_sell_CNY": "系统售电收益(CNY)",
    "F1_net_CNY": "系统净成本(CNY)",
    "F2_carbon_tCO2": "系统碳排放(tCO2)",
    "F4_curtail_MWh": "系统弃电量(MWh)",
    "renewable_utilization": "新能源利用率",
    "AI_attr_cost_CNY": "AI购电归因(CNY)",
    "AI_attr_sell_CNY": "AI售电归因(CNY)",
    "AI_attr_net_CNY": "AI净成本归因(CNY)",
    "AI_attr_carbon_tCO2": "AI碳排放归因(tCO2)",
    "AI_attr_usedRE_MWh": "AI新能源消纳归因(MWh)",
    "mean_latency_ms": "平均时延(ms)",
    "F3_latency_norm": "归一化时延",
    "mean_wait_h": "平均等待(h)",
    "migration_rate": "迁移率",
    "n_migrations": "迁移次数",
    "n_failed": "失败任务数",
    "n_scheduled": "成功调度数",
    "n_tasks": "任务总数",
    "elapsed_sec": "求解耗时(s)",
    "topsis_closeness": "TOPSIS贴近度",
    "topsis_rank": "TOPSIS排名",
}


def _load_packs_from_disk() -> Dict[str, dict]:
    with open(RES_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    packs = {}
    for label, key in METHODS:
        m = meta[key].copy()
        sched_path = RES_DIR / f"schedule_{key}.csv"
        hourly_path = RES_DIR / f"hourly_{key}.csv"
        if sched_path.exists():
            m["sched"] = pd.read_csv(sched_path)
        if hourly_path.exists():
            m["hourly"] = pd.read_csv(hourly_path)
        packs[label] = {"metrics": m, "sched": m.get("sched")}
    return packs


def _recompute_packs() -> Dict[str, dict]:
    from data import load_all
    from model.scheduler import schedule

    data = load_all()
    tasks, infra, lat, cube = data["tasks"], data["infra"], data["lat"], data["cube"]
    packs = {}
    for label, mode in METHODS:
        sched, pack = schedule(tasks, infra, lat, cube, mode=mode)
        packs[label] = {"metrics": pack["metrics"], "sched": sched}
    return packs


def _derived_feasibility(m: dict) -> dict:
    n_tasks = max(int(m.get("n_tasks", 0)), 1)
    n_sched = int(m.get("n_scheduled", 0))
    sla = int(m.get("sla_violations", 0))
    bal = float(m.get("balance_residual_max", 0))
    end_max = float(m.get("end_hour_max", 0))
    return {
        "schedule_success_rate": n_sched / n_tasks,
        "sla_violation_rate": sla / max(n_sched, 1),
        "balance_feasible": int(bal < 1e-6),
        "settlement_feasible": int(end_max <= SETTLEMENT - 1 + 1e-6),
    }


def _hourly_summary(hourly: Optional[pd.DataFrame]) -> dict:
    if hourly is None or len(hourly) == 0:
        return {}
    h = hourly.copy()
    reg_util = h.groupby("Region")["Utilization"].mean()
    return {
        "hourly_total_buy_CNY": h["BuyCost_CNY"].sum(),
        "hourly_total_sell_CNY": h["SellRev_CNY"].sum(),
        "hourly_total_carbon_tCO2": h["CarbonEmission_tCO2"].sum(),
        "hourly_total_curtail_MWh": h["Curtailment_MW"].sum(),
        "avg_gpu_utilization": h["Utilization"].mean(),
        **{f"util_{r}": float(reg_util.get(r, 0)) for r in REGIONS},
    }


def _schedule_summary(sched: Optional[pd.DataFrame]) -> dict:
    if sched is None or len(sched) == 0:
        return {}
    out = {}
    if "TaskType" in sched.columns:
        for t in TASK_TYPES:
            sub = sched[sched["TaskType"] == t]
            if len(sub) == 0:
                continue
            out[f"count_{t}"] = len(sub)
            out[f"mig_rate_{t}"] = float(sub["Migrated"].mean()) if "Migrated" in sub.columns else 0.0
            out[f"lat_ms_{t}"] = float(sub["Latency_ms"].mean()) if "Latency_ms" in sub.columns else 0.0
            out[f"wait_h_{t}"] = float(sub["Wait_h"].mean()) if "Wait_h" in sub.columns else 0.0
    if "Migrated" in sched.columns:
        mig = sched[sched["Migrated"] == 1]
        out["mig_ai_training"] = int((mig["TaskType"] == "AITraining").sum()) if len(mig) else 0
        out["mig_realtime"] = int((mig["TaskType"] == "RealTimeInference").sum()) if len(mig) else 0
        out["mig_batch"] = int((mig["TaskType"] == "BatchInference").sum()) if len(mig) else 0
    return out


def _method_topsis(rows: List[dict], w: Optional[Weights] = None) -> List[float]:
    if w is None:
        w = Weights()
    if len(rows) < 2:
        return [1.0] * len(rows)

    def col(key, default=0.0):
        return np.array([float(r.get(key, default)) for r in rows], float)

    mat = np.column_stack(
        [
            _minmax(col("AI_attr_net_CNY")),
            _minmax(col("AI_attr_carbon_tCO2")),
            _minmax(col("F4_curtail_MWh")),
            _minmax(-col("renewable_utilization")),
            _minmax(col("mean_latency_ms")),
            _minmax(col("migration_rate")),
            _minmax(col("mean_wait_h")),
        ]
    )
    weights = np.array(
        [w.cost, w.carbon, w.curtail, w.renewable, w.latency, w.migration, w.wait], float
    )
    weights /= weights.sum()
    weighted = mat * weights
    ideal = weighted.min(axis=0)
    nadir = weighted.max(axis=0)
    d_pos = np.linalg.norm(weighted - ideal, axis=1)
    d_neg = np.linalg.norm(weighted - nadir, axis=1)
    return list(d_neg / (d_pos + d_neg + 1e-12))


def build_method_metrics(packs: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for label, pack in packs.items():
        m = pack["metrics"].copy()
        row = {"Method": label}
        row.update({
            k: v for k, v in m.items()
            if k not in ("hourly", "sched") and not isinstance(v, (pd.DataFrame, dict))
        })
        row.update(_derived_feasibility(m))
        row.update(_hourly_summary(m.get("hourly")))
        row.update(_schedule_summary(pack.get("sched")))
        rows.append(row)

    closeness = _method_topsis(rows)
    for row, c in zip(rows, closeness):
        row["topsis_closeness"] = c
    order = np.argsort(-np.array(closeness))
    rank = np.empty(len(rows), int)
    rank[order] = np.arange(1, len(rows) + 1)
    for row, r in zip(rows, rank):
        row["topsis_rank"] = int(r)

    return pd.DataFrame(rows)


def build_delta_table(wide: pd.DataFrame, baseline: str = "Baseline") -> pd.DataFrame:
    if baseline not in wide["Method"].values:
        return pd.DataFrame()
    b = wide[wide["Method"] == baseline].iloc[0]
    keys = [
        "renewable_utilization", "AI_attr_carbon_tCO2", "AI_attr_sell_CNY", "AI_attr_net_CNY",
        "F4_curtail_MWh", "mean_latency_ms", "migration_rate", "n_migrations", "topsis_closeness",
    ]
    rows = []
    for _, row in wide.iterrows():
        if row["Method"] == baseline:
            continue
        rec = {"Method": row["Method"], "Baseline": baseline}
        for k in keys:
            bv, cv = float(b[k]), float(row[k])
            if k == "renewable_utilization":
                rec[f"{k}_delta_pp"] = (cv - bv) * 100
            elif k == "AI_attr_sell_CNY" and bv != 0:
                rec[f"{k}_improve_pct"] = (cv - bv) / abs(bv) * 100
            elif k in ("AI_attr_carbon_tCO2", "F4_curtail_MWh", "AI_attr_net_CNY") and bv != 0:
                rec[f"{k}_improve_pct"] = (bv - cv) / abs(bv) * 100
            else:
                rec[f"{k}_delta"] = cv - bv
        rows.append(rec)
    return pd.DataFrame(rows)


def build_long_table(wide: pd.DataFrame) -> pd.DataFrame:
    skip = {"Method", "mode"}
    category_map = {
        "schedule_success_rate": "可行性", "sla_violation_rate": "可行性",
        "balance_feasible": "可行性", "settlement_feasible": "可行性",
        "F1_cost_CNY": "系统层", "F1_sell_CNY": "系统层", "F1_net_CNY": "系统层",
        "F2_carbon_tCO2": "系统层", "F4_curtail_MWh": "系统层", "renewable_utilization": "系统层",
        "AI_attr_cost_CNY": "AI归因", "AI_attr_sell_CNY": "AI归因", "AI_attr_net_CNY": "AI归因",
        "AI_attr_carbon_tCO2": "AI归因", "AI_attr_usedRE_MWh": "AI归因",
        "mean_latency_ms": "服务质量", "F3_latency_norm": "服务质量", "mean_wait_h": "服务质量",
        "migration_rate": "服务质量", "n_migrations": "服务质量",
        "n_failed": "可行性", "n_scheduled": "可行性", "n_tasks": "可行性",
        "topsis_closeness": "综合评价", "topsis_rank": "综合评价",
    }
    rows = []
    for _, r in wide.iterrows():
        method = r["Method"]
        for col in wide.columns:
            if col in skip or col.startswith("util_") or col.startswith("count_"):
                continue
            val = r[col]
            if pd.isna(val):
                continue
            rows.append({
                "Method": method,
                "Metric": col,
                "Metric_CN": METRIC_CN.get(col, col),
                "Category": category_map.get(col, "其他"),
                "Value": val,
            })
    return pd.DataFrame(rows)


def build_task_type_table(packs: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for label, pack in packs.items():
        sched = pack.get("sched")
        if sched is None or "TaskType" not in sched.columns:
            continue
        for t in TASK_TYPES:
            sub = sched[sched["TaskType"] == t]
            if len(sub) == 0:
                continue
            rows.append({
                "Method": label,
                "TaskType": t,
                "Task_CN": TASK_CN[t],
                "Count": len(sub),
                "Migrated": int(sub["Migrated"].sum()) if "Migrated" in sub.columns else 0,
                "Migration_rate": float(sub["Migrated"].mean()) if "Migrated" in sub.columns else 0.0,
                "Mean_latency_ms": float(sub["Latency_ms"].mean()) if "Latency_ms" in sub.columns else np.nan,
                "Mean_wait_h": float(sub["Wait_h"].mean()) if "Wait_h" in sub.columns else np.nan,
                "SLA_violations": int((sub["OnTime"] == 0).sum()) if "OnTime" in sub.columns else 0,
            })
    return pd.DataFrame(rows)


def _fmt_cell(val, fmt: str) -> str:
    if fmt == "{}":
        if val in (1, 1.0, True):
            return "是"
        if val in (0, 0.0, False):
            return "否"
        return str(val)
    try:
        return fmt.format(float(val))
    except (TypeError, ValueError):
        return str(val)


def _print_eval_table(wide: pd.DataFrame) -> None:
    """控制台直接打印 Baseline vs CarbonAware 评价表."""
    methods = list(wide["Method"])
    col_w = max(14, max(len(m) for m in methods) + 2)

    print("\n" + "=" * 72)
    print("问题2 · 评价结果（Baseline vs CarbonAware）")
    print("=" * 72)
    header = f"{'指标':<22}" + "".join(f"{m:>{col_w}}" for m in methods)
    print(header)
    print("-" * len(header))

    for key, cn, fmt in DISPLAY_METRICS:
        if key not in wide.columns:
            continue
        cells = []
        for m in methods:
            row = wide[wide["Method"] == m]
            val = row.iloc[0][key] if len(row) else "—"
            cells.append(_fmt_cell(val, fmt))
        line = f"{cn:<22}" + "".join(f"{c:>{col_w}}" for c in cells)
        print(line)

    print("=" * 72)


def _markdown_summary(wide: pd.DataFrame, delta: pd.DataFrame) -> str:
    def g(method, key, fmt="{:.4g}"):
        row = wide[wide["Method"] == method]
        if len(row) == 0:
            return "—"
        return fmt.format(float(row.iloc[0][key]))

    lines = [
        "# 问题2 · 评价指标汇总（Baseline vs CarbonAware）\n",
        "## 1. 可行性指标\n",
        "| 方法 | 调度成功率 | SLA违约率 | 能量平衡 | 2405前结清 |",
        "|------|-----------|----------|---------|-----------|",
    ]
    for m in wide["Method"]:
        bf = float(wide[wide["Method"] == m]["balance_feasible"].iloc[0])
        sf = float(wide[wide["Method"] == m]["settlement_feasible"].iloc[0])
        lines.append(
            f"| {m} | {g(m, 'schedule_success_rate', '{:.2%}')} | {g(m, 'sla_violation_rate', '{:.2%}')} "
            f"| {'是' if bf else '否'} | {'是' if sf else '否'} |"
        )

    lines += [
        "\n## 2. 系统层指标\n",
        "| 方法 | 购电(CNY) | 售电(CNY) | 净成本(CNY) | 碳排(tCO2) | 弃电(MWh) | 新能源利用率 |",
        "|------|----------|----------|------------|-----------|----------|-------------|",
    ]
    for m in wide["Method"]:
        lines.append(
            f"| {m} | {g(m,'F1_cost_CNY','{:.2e}')} | {g(m,'F1_sell_CNY','{:.2e}')} | {g(m,'F1_net_CNY','{:.2e}')} "
            f"| {g(m,'F2_carbon_tCO2','{:.2f}')} | {g(m,'F4_curtail_MWh','{:.0f}')} | {g(m,'renewable_utilization','{:.2%}')} |"
        )

    lines += [
        "\n## 3. AI归因指标\n",
        "| 方法 | AI购电(CNY) | AI售电(CNY) | AI净成本(CNY) | AI碳排(tCO2) | AI消纳(MWh) |",
        "|------|------------|------------|--------------|-------------|------------|",
    ]
    for m in wide["Method"]:
        lines.append(
            f"| {m} | {g(m,'AI_attr_cost_CNY','{:.2e}')} | {g(m,'AI_attr_sell_CNY','{:.2e}')} "
            f"| {g(m,'AI_attr_net_CNY','{:.2e}')} | {g(m,'AI_attr_carbon_tCO2','{:.2f}')} | {g(m,'AI_attr_usedRE_MWh','{:.0f}')} |"
        )

    lines += [
        "\n## 4. 服务质量\n",
        "| 方法 | 平均时延(ms) | 平均等待(h) | 迁移率 | 迁移次数 |",
        "|------|-------------|------------|--------|---------|",
    ]
    for m in wide["Method"]:
        lines.append(
            f"| {m} | {g(m,'mean_latency_ms','{:.3f}')} | {g(m,'mean_wait_h','{:.3f}')} "
            f"| {g(m,'migration_rate','{:.2%}')} | {g(m,'n_migrations','{:.0f}')} |"
        )

    lines += [
        "\n## 5. TOPSIS 综合评价\n",
        "| 方法 | 贴近度 | 排名 |",
        "|------|--------|------|",
    ]
    for m in wide["Method"]:
        lines.append(f"| {m} | {g(m,'topsis_closeness','{:.4f}')} | {g(m,'topsis_rank','{:.0f}')} |")

    if len(delta):
        lines += ["\n## 6. 相对 Baseline 改进\n", delta.to_markdown(index=False)]

    lines += [
        "\n---\n",
        "数据: `evaluation_metrics_wide.csv` · `evaluation_metrics_long.csv` · `evaluation_delta.csv`",
    ]
    return "\n".join(lines)


def run_metrics_report(packs: Optional[Dict[str, dict]] = None, verbose: bool = True) -> dict:
    RES_DIR.mkdir(parents=True, exist_ok=True)

    if packs is None:
        packs = _load_packs_from_disk()

    wide = build_method_metrics(packs)
    long_df = build_long_table(wide)
    delta = build_delta_table(wide)
    task_df = build_task_type_table(packs)

    paths = {
        "wide": RES_DIR / "evaluation_metrics_wide.csv",
        "long": RES_DIR / "evaluation_metrics_long.csv",
        "delta": RES_DIR / "evaluation_delta.csv",
        "task": RES_DIR / "evaluation_by_task_type.csv",
        "md": RES_DIR / "Q2_评价指标汇总.md",
    }
    wide.to_csv(paths["wide"], index=False, encoding="utf-8-sig")
    long_df.to_csv(paths["long"], index=False, encoding="utf-8-sig")
    delta.to_csv(paths["delta"], index=False, encoding="utf-8-sig")
    task_df.to_csv(paths["task"], index=False, encoding="utf-8-sig")
    paths["md"].write_text(_markdown_summary(wide, delta), encoding="utf-8")

    if verbose:
        print("[metrics] 评价指标已导出:")
        for k, p in paths.items():
            print(f"  [{k}] {p}")
        _print_eval_table(wide)

    return {"wide": wide, "long": long_df, "delta": delta, "task": task_df, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="生成问题2全部评价指标")
    parser.add_argument("--recompute", action="store_true", help="重新调度 Baseline / CarbonAware（耗时）")
    args = parser.parse_args()

    if args.recompute:
        print("[metrics] 重新调度 Baseline / CarbonAware ...")
        packs = _recompute_packs()
    else:
        print("[metrics] 从 results/ 加载已有结果 ...")
        packs = _load_packs_from_disk()

    run_metrics_report(packs)


if __name__ == "__main__":
    main()
