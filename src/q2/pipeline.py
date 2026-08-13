# -*- coding: utf-8 -*-
"""
问题2 · 精英版碳感知调度 — 主入口

  python main.py q2              # 完整流程（含 Pareto 扫描）
  python main.py q2 --fast       # 跳过 Pareto 权重扫描
  python main.py q2 --viz-only   # 仅重绘图表（360dpi白底）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd


from config import INTERACTIVE_DIR, RES_DIR, W_CARBON, W_COST, W_RENEWABLE
from data import load_all
from model.pareto import extract_pareto_front, run_pareto_sweep
from model.scheduler import schedule
from viz.interactive import build_all_interactive
from viz.static import plot_all_static


def _flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "hourly" and not isinstance(v, (pd.DataFrame, dict))}


def _load_viz_packs():
    """从已有 results 加载可视化所需数据."""
    with open(RES_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    sched_b = pd.read_csv(RES_DIR / "schedule_baseline.csv")
    sched_c = pd.read_csv(RES_DIR / "schedule_carbon.csv")
    hb = pd.read_csv(RES_DIR / "hourly_baseline.csv")
    hc = pd.read_csv(RES_DIR / "hourly_carbon.csv")
    mb = meta["baseline"].copy()
    mc = meta["carbon"].copy()
    mb["hourly"] = hb
    mc["hourly"] = hc
    pack_b = {"metrics": mb, "sched": sched_b}
    pack_c = {"metrics": mc, "sched": sched_c}
    pareto_df = front_df = None
    p_path = RES_DIR / "pareto_sweep.csv"
    if p_path.exists():
        pareto_df = pd.read_csv(p_path)
        f_path = RES_DIR / "pareto_front.csv"
        if f_path.exists():
            front_df = pd.read_csv(f_path)
    return pack_b, pack_c, pareto_df, front_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="跳过 Pareto 权重扫描")
    parser.add_argument("--viz-only", action="store_true", help="仅重绘图表（不重新调度）")
    args = parser.parse_args()

    if args.viz_only:
        from data import load_latency
        from config import FIG_DPI
        from report.metrics import run_metrics_report
        print(f"[viz-only] 重绘图表 ({FIG_DPI}dpi, 白底) ...")
        pack_b, pack_c, pareto_df, front_df = _load_viz_packs()
        lat = load_latency()
        plot_all_static(pack_b, pack_c, pareto_df, front_df)
        build_all_interactive(pack_b, pack_c, lat, pareto_df, front_df)
        run_metrics_report()
        print("完成。")
        return

    print("=" * 72)
    print("Q2 ELITE | TOPSIS多准则 × 边际能量归因 × 跨区迁移")
    print(f"  默认权重: cost={W_COST} carbon={W_CARBON} renewable={W_RENEWABLE}")
    print("=" * 72)

    data = load_all()
    tasks, infra, lat, cube = data["tasks"], data["infra"], data["lat"], data["cube"]

    print("\n[1/4] Baseline ...")
    sched_b, pack_b = schedule(tasks, infra, lat, cube, mode="baseline")
    mb = pack_b["metrics"]
    print(f"  AI电费={mb['AI_attr_cost_CNY']:.2e}  mig={mb['migration_rate']*100:.2f}%  {mb['elapsed_sec']}s")

    print("\n[2/4] CarbonAware (TOPSIS) ...")
    sched_c, pack_c = schedule(tasks, infra, lat, cube, mode="carbon")
    mc = pack_c["metrics"]
    print(
        f"  AI电费={mc['AI_attr_cost_CNY']:.2e}  AI碳={mc['AI_attr_carbon_tCO2']:.0f}  "
        f"eta={mc['renewable_utilization']*100:.2f}%  mig={mc['n_migrations']}  lat={mc['mean_latency_ms']:.2f}ms"
    )

    pareto_df = front_df = None
    if not args.fast:
        print("\n[3/4] Pareto 权重扫描 ...")
        pareto_df = run_pareto_sweep(tasks, infra, lat, cube)
        pareto_df.to_csv(RES_DIR / "pareto_sweep.csv", index=False, encoding="utf-8-sig")
        front_df = extract_pareto_front(
            pareto_df,
            ["AI_attr_cost_CNY", "AI_attr_carbon_tCO2"],
        )
        front_df.to_csv(RES_DIR / "pareto_front.csv", index=False, encoding="utf-8-sig")
        print(f"  Pareto非支配解: {len(front_df)}/{len(pareto_df)}")
    else:
        print("\n[3/4] Pareto 扫描已跳过 (--fast)")

    # 导出 CSV
    for name, sdf, pack in [
        ("baseline", sched_b, pack_b),
        ("carbon", sched_c, pack_c),
    ]:
        sdf.to_csv(RES_DIR / f"schedule_{name}.csv", index=False, encoding="utf-8-sig")
        pack["metrics"]["hourly"].to_csv(RES_DIR / f"hourly_{name}.csv", index=False, encoding="utf-8-sig")

    cmp = pd.DataFrame(
        [
            {"Method": "Baseline", **_flat(mb)},
            {"Method": "CarbonAware", **_flat(mc)},
        ]
    )
    cmp.to_csv(RES_DIR / "compare_metrics.csv", index=False, encoding="utf-8-sig")

    mig = sched_c[sched_c["Migrated"] == 1]
    if len(mig):
        mig.groupby(["SourceRegion", "ExecRegion", "TaskType"]).size().reset_index(name="Count").to_csv(
            RES_DIR / "migration_od.csv", index=False, encoding="utf-8-sig"
        )

    meta = {
        "baseline": _flat(mb),
        "carbon": _flat(mc),
        "delta_vs_baseline": {
            "AI_sell_gain_CNY": mc["AI_attr_sell_CNY"] - mb["AI_attr_sell_CNY"],
            "AI_carbon_save_tCO2": mb["AI_attr_carbon_tCO2"] - mc["AI_attr_carbon_tCO2"],
            "eta_pp": (mc["renewable_utilization"] - mb["renewable_utilization"]) * 100,
            "migrations": mc["n_migrations"],
        },
        "model": {
            "decision": "执行区域 + 开工时刻",
            "objectives": "电费/碳排/弃电/新能源消纳/时延/迁移",
            "method": "分层序贯 + TOPSIS + 迁移门槛",
            "energy": "附件1统一口径，储能项=0",
        },
    }
    with open(RES_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n[4/5] 可视化 ...")
    pack_b["sched"], pack_c["sched"] = sched_b, sched_c
    plot_all_static(pack_b, pack_c, pareto_df, front_df)
    build_all_interactive(pack_b, pack_c, lat, pareto_df, front_df)

    print("\n[5/5] 评价指标 ...")
    from report.metrics import run_metrics_report
    run_metrics_report({
        "Baseline": pack_b,
        "CarbonAware": pack_c,
    })

    db = meta["delta_vs_baseline"]
    report = f"""# 问题2 · 精英版碳感知调度结果

## 模型架构

1. **决策变量**：执行区域 $r_i$、开工时刻 $T_i^{{start}}$
2. **负荷模型**：$AI\\_IT=\\sum GPU\\cdot Overlap\\cdot p_\\tau$，$Total=IT\\times PUE$
3. **能量结算**：附件1功率平衡（Q2储能=0）
4. **多目标**：TOPSIS + 加权 $(\\Delta Cost, \\Delta Carbon, \\Delta Curt, \\Delta UsedRE, Latency, Migration)$
5. **策略**：实时本地 → 批量时移 → 训练跨区迁移

## AI归因主结果

| 指标 | Baseline | CarbonAware |
|------|----------|-------------|
| AI售电归因 (CNY) | {mb['AI_attr_sell_CNY']:.2e} | {mc['AI_attr_sell_CNY']:.2e} |
| AI购电归因 (CNY) | {mb['AI_attr_cost_CNY']:.2e} | {mc['AI_attr_cost_CNY']:.2e} |
| AI碳排 (tCO₂) | {mb['AI_attr_carbon_tCO2']:.0f} | {mc['AI_attr_carbon_tCO2']:.0f} |
| 新能源利用率 | {mb['renewable_utilization']*100:.2f}% | {mc['renewable_utilization']*100:.2f}% |
| 迁移次数 | {mb.get('n_migrations',0)} | {mc['n_migrations']} |
| 平均时延 (ms) | {mb['mean_latency_ms']:.2f} | {mc['mean_latency_ms']:.2f} |

### vs Baseline
- AI售电归因提升 **{db['AI_sell_gain_CNY']:.2e}** CNY
- AI碳减排 **{db['AI_carbon_save_tCO2']:.2f}** tCO₂
- 迁移 **{db['migrations']}** 次

## 输出

- 静态图：`figures/`
- 交互图：`interactive/`（Plotly HTML）
- 数据：`results/`

```powershell
python main.py q2
python main.py q2 --fast
```
"""
    (RES_DIR / "Q2_精英版结果报告.md").write_text(report, encoding="utf-8")

    print(f"\n完成 → {RES_DIR}")
    print(f"交互图 → {INTERACTIVE_DIR}")


if __name__ == "__main__":
    main()
