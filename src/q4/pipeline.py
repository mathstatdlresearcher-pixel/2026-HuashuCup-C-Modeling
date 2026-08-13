# -*- coding: utf-8 -*-
"""
问题4 · 多区域算—储—电协同优化 — 主入口

  python main.py q4                 # 默认：敏感性场景 + MOEA/D
  python main.py q4 --fast          # 子样本任务，快速验证
  python main.py q4 --full-matrix   # 全 3×3×3×4 场景矩阵（耗时）
  python main.py q4 --compare       # 八方法对比实验（推荐）
  python main.py q4 --compare --fast
  python main.py q4 --viz-only      # 仅从 results 重绘
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd


from config import (
    CARBON_SCENARIOS,
    FIG_DIR,
    MOEAD_GEN,
    MOEAD_POP,
    PRESET_POLICIES,
    PRICING_SCENARIOS,
    RE_SCENARIOS,
    RES_DIR,
)
from core.joint_data import load_joint_bundle
from core.joint_evaluator import (
    EvalResult,
    evaluate_policy,
    make_scenario_spec,
    run_scenario_matrix,
)
from eval.compare import METHOD_SPECS, build_master_table, run_all_comparisons
from solver.moead import pick_compromise, run_moead
from core.scheduler_bridge import PolicyVector


def run_compare_experiments(bundle, progress_every, task_subset):
    print("\n[compare] 八方法对比实验 ...")
    raw, store = run_all_comparisons(bundle, progress_every, task_subset)
    raw.to_csv(RES_DIR / "comparison_raw_metrics.csv", index=False, encoding="utf-8-sig")
    master = build_master_table(raw)
    master.to_csv(RES_DIR / "comparison_master_table.csv", index=False, encoding="utf-8-sig")
    lines = ["# 问题4 · 对比实验主表\n", "## 实验设置\n"]
    for label, key, sm, st, desc in METHOD_SPECS:
        lines.append(f"- **{label}**：{desc}\n")
    lines += ["\n## 指标对比\n", master.to_markdown(index=False)]
    (RES_DIR / "Q4_对比实验主表.md").write_text("\n".join(lines), encoding="utf-8")
    if "baseline" in store:
        store["baseline"].result.hourly.to_csv(RES_DIR / "hourly_baseline_method.csv", index=False, encoding="utf-8-sig")
    if "proposed" in store:
        store["proposed"].result.hourly.to_csv(RES_DIR / "hourly_proposed_method.csv", index=False, encoding="utf-8-sig")
        mig = store["proposed"].result.schedule
        if len(mig) and "Migrated" in mig.columns:
            m = mig[mig["Migrated"] == 1]
            if len(m):
                m.groupby(["SourceRegion", "ExecRegion"]).size().reset_index(name="Count").to_csv(
                    RES_DIR / "migration_od_proposed.csv", index=False, encoding="utf-8-sig")
    print("\n[compare] 主表:")
    print(master[["方法", "碳排放(tCO2)", "区域峰值净购(MW)", "迁移次数", "碳减排(%)", "峰值削减(%)"]].to_string(index=False))
    return raw, master, store


def _ref_spec():
    return make_scenario_spec("Medium", "TOU_Original", "Baseline")


def run_sensitivity_slices(bundle, progress_every: int, task_subset) -> tuple[pd.DataFrame, dict]:
    rows = []
    store: dict[str, EvalResult] = {}

    def _run(name, policy, spec):
        res = evaluate_policy(bundle, policy, spec, name, progress_every, task_subset)
        d = res.metrics.to_dict()
        d["matrix_key"] = f"{spec.tag}::{name}"
        rows.append(d)
        store[d["matrix_key"]] = res
        print(f"  [OK] {d['matrix_key']}  mig={d['n_migrations']}  carbon={d['total_carbon_tCO2']:.0f}")
        return res

    ref = _ref_spec()
    base_pol = PolicyVector(w_cost=0.50, w_carbon=0.10, w_renewable=0.15, w_latency=0.12,
                            w_migration=0.08, gc_keep=0.90, peak_discharge=0.04, mig_min_gain=0.025)
    _run("Baseline_Joint", base_pol, ref)

    for pname, pdict in PRESET_POLICIES.items():
        _run(pname, PolicyVector(**pdict), ref)

    for cname in CARBON_SCENARIOS:
        _run("Balanced", PolicyVector(**PRESET_POLICIES["Balanced"]),
             make_scenario_spec(cname, "TOU_Original", "Baseline"))

    for pname in PRICING_SCENARIOS:
        _run("Balanced", PolicyVector(**PRESET_POLICIES["Balanced"]),
             make_scenario_spec("Medium", pname, "Baseline"))

    for rname in RE_SCENARIOS:
        _run("Balanced", PolicyVector(**PRESET_POLICIES["Balanced"]),
             make_scenario_spec("Medium", "TOU_Original", rname))

    return pd.DataFrame(rows), store


def run_moead_search(bundle, progress_every: int, task_subset, n_pop: int, n_gen: int):
    spec = _ref_spec()
    cache: dict = {}

    def evaluate_fn(policy: PolicyVector):
        key = tuple(round(x, 4) for x in policy.to_array())
        if key in cache:
            return cache[key]
        res = evaluate_policy(bundle, policy, spec, "MOEA_D", progress_every, task_subset)
        f = res.metrics.objective_vector()
        cache[key] = (f, res)
        return f, res

    print(f"\n[MOEA/D] pop={n_pop} gen={n_gen}  reference={spec.tag}")
    policies, F, archive = run_moead(evaluate_fn, n_pop=n_pop, n_gen=n_gen)
    best_pol, best_res = pick_compromise(F, policies, archive)
    return best_pol, best_res, pd.DataFrame([m.metrics.to_dict() for m in archive]), F


def _strategy_summary(df: pd.DataFrame, moead_policy: PolicyVector | None, moead_metrics: dict) -> pd.DataFrame:
    rows = []
    ref = df[df["scenario"].str.contains("Medium\\|TOU_Original\\|Baseline", regex=True)]
    for pname in list(PRESET_POLICIES) + ["Baseline_Joint"]:
        sub = ref[ref["policy"] == pname]
        if not len(sub):
            continue
        r = sub.iloc[0]
        rows.append({
            "策略": pname,
            "净成本(CNY)": r["total_net_cost_CNY"],
            "碳排(tCO2)": r["total_carbon_tCO2"],
            "时延归一化": r["mean_latency_norm"],
            "QoS惩罚": r["qos_penalty"],
            "新能源利用率": r["renewable_utilization"],
            "区域峰值净购(MW)": r["peak_regional_net_import_MW"],
            "迁移次数": r["n_migrations"],
        })
    if moead_policy and moead_metrics:
        rows.append({
            "策略": "MOEA_D_Best",
            "净成本(CNY)": moead_metrics["total_net_cost_CNY"],
            "碳排(tCO2)": moead_metrics["total_carbon_tCO2"],
            "时延归一化": moead_metrics["mean_latency_norm"],
            "QoS惩罚": moead_metrics["qos_penalty"],
            "新能源利用率": moead_metrics["renewable_utilization"],
            "区域峰值净购(MW)": moead_metrics["peak_regional_net_import_MW"],
            "迁移次数": moead_metrics["n_migrations"],
            "算力权重": str(moead_policy.to_array()[:4].round(3)),
            "储能参数": f"gc={moead_policy.gc_keep:.2f}, pk={moead_policy.peak_discharge:.2f}",
        })
    return pd.DataFrame(rows)


def _write_report(df, strategy_df, moead_policy):
    lines = [
        "# 问题4 · 多区域算—储—电协同优化\n",
        "## 模型架构\n",
        "- **上层**：碳感知任务调度（TOPSIS + 边际能量归因 + 跨区迁移）\n",
        "- **下层**：分区储能协同 LP（RE 替代网购充电 + 峰值净购削峰 + 碳约束）\n",
        "- **求解器**：MOEA/D 多目标分解进化 + 场景敏感性分析\n",
        "\n## 六维权衡目标\n",
        "1. 系统净运行成本  2. 碳排放  3. 网络时延  4. QoS（SLA+等待）\n",
        "5. 新能源利用率  6. 区域峰值净购电\n",
        "\n## 策略对比（参考场景 Medium|TOU|Baseline）\n",
        strategy_df.to_markdown(index=False),
        "\n## 场景敏感性（节选）\n",
        df.sort_values("total_carbon_tCO2").head(12).to_markdown(index=False),
    ]
    if moead_policy:
        lines += [
            "\n## MOEA/D 推荐策略参数\n",
            f"- 算力权重 [cost,carbon,re,lat]: {moead_policy.to_array()[:4].round(3).tolist()}\n",
            f"- 储能 gc_keep={moead_policy.gc_keep:.3f}, peak_discharge={moead_policy.peak_discharge:.3f}\n",
            f"- 迁移门槛 mig_min_gain={moead_policy.mig_min_gain:.3f}\n",
        ]
    (RES_DIR / "Q4_完整解题报告.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="15000 任务子样本")
    parser.add_argument("--full-matrix", action="store_true", help="全场景矩阵")
    parser.add_argument("--compare", action="store_true", help="八方法对比实验（推荐）")
    parser.add_argument("--viz-only", action="store_true")
    parser.add_argument("--moead-pop", type=int, default=MOEAD_POP)
    parser.add_argument("--moead-gen", type=int, default=MOEAD_GEN)
    parser.add_argument("--skip-moead", action="store_true")
    args = parser.parse_args()

    if args.viz_only:
        from viz.pro import plot_all
        plot_all()
        try:
            from viz.axes import plot_all_scenario_axes
            plot_all_scenario_axes()
        except Exception as exc:
            print("[viz] 场景轴图跳过:", exc)
        print("可视化完成。")
        return

    task_subset = 15000 if args.fast else None
    progress = 20000 if not args.fast else 5000
    bundle = load_joint_bundle()

    if not args.full_matrix:
        print("=" * 72)
        print("Q4 | 八方法对比实验 + 白底可视化")
        print(f"  tasks={'15000(fast)' if task_subset else '50000(full)'}  mig_cap=150")
        print("=" * 72)
        run_compare_experiments(bundle, progress, task_subset)
        print("\n[viz] 生成图表 ...")
        from viz.pro import plot_all_viz
        plot_all_viz(pd.read_csv(RES_DIR / "comparison_master_table.csv"))
        print("\n完成。见 results/comparison_master_table.csv 与 figures/")
        return

    print("=" * 72)
    print("Q4 | 全场景矩阵模式")
    print("=" * 72)

    if args.full_matrix:
        print("\n[1/3] 全场景矩阵 ...")
        df, store = run_scenario_matrix(bundle, progress, task_subset)
    else:
        print("\n[1/3] 敏感性场景切片 ...")
        df, store = run_sensitivity_slices(bundle, progress, task_subset)

    df.to_csv(RES_DIR / "scenario_metrics.csv", index=False, encoding="utf-8-sig")

    moead_policy = None
    moead_metrics = {}
    moead_archive = pd.DataFrame()
    if not args.skip_moead:
        print("\n[2/3] MOEA/D Pareto 搜索 ...")
        moead_policy, moead_res, moead_archive, F = run_moead_search(
            bundle, progress, task_subset, args.moead_pop, args.moead_gen
        )
        moead_metrics = moead_res.metrics.to_dict()
        moead_metrics["policy"] = "MOEA_D_Best"
        moead_metrics["matrix_key"] = f"Medium|TOU_Original|Baseline::MOEA_D_Best"
        df = pd.concat([df, pd.DataFrame([moead_metrics])], ignore_index=True)
        df.to_csv(RES_DIR / "scenario_metrics.csv", index=False, encoding="utf-8-sig")
        moead_archive.to_csv(RES_DIR / "moead_archive.csv", index=False, encoding="utf-8-sig")
        np.save(RES_DIR / "moead_front.npy", F)
        with open(RES_DIR / "moead_policy.json", "w", encoding="utf-8") as f:
            json.dump({
                "policy_array": moead_policy.to_array().tolist(),
                "gc_keep": moead_policy.gc_keep,
                "peak_discharge": moead_policy.peak_discharge,
                "mig_min_gain": moead_policy.mig_min_gain,
                "metrics": moead_metrics,
            }, f, ensure_ascii=False, indent=2)
        moead_res.hourly.to_csv(RES_DIR / "hourly_moead_best.csv", index=False, encoding="utf-8-sig")
        moead_res.schedule.to_csv(RES_DIR / "schedule_moead_best.csv", index=False, encoding="utf-8-sig")
        store["MOEA_D_Best"] = moead_res

    # 导出 Balanced / Migration_Aware / MOEA-D 调度与迁移 OD
    ref_key = "Medium|TOU_Original|Baseline::Balanced"
    mig_key = "Medium|TOU_Original|Baseline::Migration_Aware"
    for key, sched_name in [(ref_key, "balanced"), (mig_key, "migration_aware")]:
        if key in store:
            store[key].hourly.to_csv(RES_DIR / f"hourly_{sched_name}_ref.csv", index=False, encoding="utf-8-sig")
            store[key].schedule.to_csv(RES_DIR / f"schedule_{sched_name}_ref.csv", index=False, encoding="utf-8-sig")

    def _export_migration_od(res: EvalResult, tag: str):
        mig = res.schedule[res.schedule["Migrated"] == 1]
        if len(mig) == 0:
            return
        od = mig.groupby(["SourceRegion", "ExecRegion"], as_index=False).agg(
            Count=("TaskID", "count"),
            GPU_h=("GPU_Demand", "sum"),
        )
        od.to_csv(RES_DIR / f"migration_od_{tag}.csv", index=False, encoding="utf-8-sig")

    if mig_key in store:
        _export_migration_od(store[mig_key], "migration_aware")
    if "MOEA_D_Best" in store:
        _export_migration_od(store["MOEA_D_Best"], "moead_best")

    strategy_df = _strategy_summary(df, moead_policy, moead_metrics)
    strategy_df.to_csv(RES_DIR / "strategy_comparison.csv", index=False, encoding="utf-8-sig")
    _write_report(df, strategy_df, moead_policy)

    print("\n[3/3] 可视化 ...")
    from viz.pro import plot_all
    plot_all()

    meta = {
        "n_scenarios": len(df),
        "task_subset": task_subset,
        "moead": moead_metrics if moead_policy else None,
    }
    (RES_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n完成。结果见 outputs/q4/results/ 与 figures/")


if __name__ == "__main__":
    main()
