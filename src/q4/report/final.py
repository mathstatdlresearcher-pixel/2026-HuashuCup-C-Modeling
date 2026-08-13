# -*- coding: utf-8 -*-
"""问题4 · 场景敏感性（Joint-Proposed）+ 完整结论文档生成."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from eval.compare import METHOD_POLICIES, evaluate_method
from core.joint_data import load_joint_bundle
from config import CARBON_SCENARIOS, RES_DIR
from scenarios.policies import SCENARIO_CONFIGS

PROPOSED = METHOD_POLICIES["proposed"]


def run_proposed_scenario_slices(bundle, task_subset: int = 15000, progress_every: int = 5000) -> pd.DataFrame:
    """Joint-Proposed 场景自适应策略敏感性（表2）."""
    rows: list = []
    for cfg in SCENARIO_CONFIGS:
        print(f"  [scenario] {cfg.label} ({cfg.carbon_name}|{cfg.pricing_name}|{cfg.re_name}) ...")
        ev_base = evaluate_method(
            bundle, "baseline", "Baseline", "data", "baseline",
            progress_every, task_subset,
            carbon_name=cfg.carbon_name, pricing_name=cfg.pricing_name, re_name=cfg.re_name,
            scenario_mode=True,
        )
        bd = ev_base.result.metrics.to_dict()
        cap_factor = CARBON_SCENARIOS[cfg.carbon_name]["cap_factor"]
        carbon_cap = bd["total_carbon_tCO2"] * cap_factor if cap_factor else None

        ev = evaluate_method(
            bundle, "proposed", "Joint-Proposed", "carbon", "proposed",
            progress_every, task_subset,
            carbon_name=cfg.carbon_name, pricing_name=cfg.pricing_name, re_name=cfg.re_name,
            scenario_mode=True,
            policy_override=cfg.policy,
            storage_profile=cfg.storage_profile,
            carbon_cap_override=carbon_cap,
        )
        d = ev.result.metrics.to_dict()
        pol = cfg.policy
        d["场景标签"] = cfg.label
        d["碳约束"] = cfg.carbon_name
        d["电价机制"] = cfg.pricing_name
        d["新能源"] = cfg.re_name
        d["自适应策略"] = cfg.strategy
        d["w_cost"] = pol.w_cost
        d["w_carbon"] = pol.w_carbon
        d["w_renewable"] = pol.w_renewable
        d["w_curtail"] = pol.w_curtail
        d["w_migration"] = pol.w_migration
        d["gc_keep"] = pol.gc_keep
        d["peak_discharge"] = pol.peak_discharge
        d["mig_min_gain"] = pol.mig_min_gain
        d["baseline_carbon_tCO2"] = bd["total_carbon_tCO2"]
        d["baseline_peak_regional_MW"] = bd["peak_regional_net_import_MW"]
        d["baseline_renewable_util"] = bd["renewable_utilization"]
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "scenario_proposed_metrics.csv", index=False, encoding="utf-8-sig")
    return df


def _strategy_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["场景标签", "自适应策略", "w_cost", "w_carbon", "w_renewable", "w_curtail",
            "w_migration", "gc_keep", "peak_discharge", "mig_min_gain"]
    t = df[cols].copy() if all(c in df.columns for c in cols) else df.copy()
    for c in ("w_cost", "w_carbon", "w_renewable", "w_curtail", "w_migration",
              "gc_keep", "peak_discharge", "mig_min_gain"):
        if c in t.columns:
            t[c] = t[c].astype(float).round(3)
    return t


def _scenario_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["碳减排(%)"] = (out["baseline_carbon_tCO2"] - out["total_carbon_tCO2"]) / out["baseline_carbon_tCO2"] * 100
    out["峰值削减(%)"] = (out["baseline_peak_regional_MW"] - out["peak_regional_net_import_MW"]) / out["baseline_peak_regional_MW"] * 100
    out["RE变化(pp)"] = (out["renewable_utilization"] - out["baseline_renewable_util"]) * 100
    ref = out[out["场景标签"] == "参考"]
    if len(ref):
        ref_row = ref.iloc[0]
        out["相对参考_碳变化(%)"] = (out["total_carbon_tCO2"] - ref_row["total_carbon_tCO2"]) / ref_row["total_carbon_tCO2"] * 100
        out["相对参考_峰值变化(MW)"] = out["peak_regional_net_import_MW"] - ref_row["peak_regional_net_import_MW"]
    cols = [
        "场景标签", "碳约束", "电价机制", "新能源", "自适应策略",
        "total_carbon_tCO2", "peak_regional_net_import_MW", "renewable_utilization",
        "mean_latency_norm", "qos_penalty", "n_migrations",
        "w_carbon", "gc_keep", "peak_discharge",
        "碳减排(%)", "峰值削减(%)", "RE变化(pp)",
    ]
    if "相对参考_碳变化(%)" in out.columns:
        cols += ["相对参考_碳变化(%)", "相对参考_峰值变化(MW)"]
    t = out[cols].copy()
    t.rename(columns={
        "total_carbon_tCO2": "碳排放(tCO2)",
        "peak_regional_net_import_MW": "区域峰值净购(MW)",
        "renewable_utilization": "新能源利用率",
        "mean_latency_norm": "时延归一化",
        "qos_penalty": "QoS惩罚",
        "n_migrations": "迁移次数",
        "w_carbon": "w_carbon",
        "gc_keep": "gc_keep",
        "peak_discharge": "peak_discharge",
    }, inplace=True)
    t["新能源利用率"] = (t["新能源利用率"].astype(float) * 100).round(2)
    t["碳排放(tCO2)"] = t["碳排放(tCO2)"].round(1)
    t["区域峰值净购(MW)"] = t["区域峰值净购(MW)"].round(2)
    for c in ("w_carbon", "gc_keep", "peak_discharge"):
        if c in t.columns:
            t[c] = t[c].astype(float).round(3)
    t["碳减排(%)"] = t["碳减排(%)"].round(2)
    t["峰值削减(%)"] = t["峰值削减(%)"].round(2)
    t["RE变化(pp)"] = t["RE变化(pp)"].round(2)
    if "相对参考_碳变化(%)" in t.columns:
        t["相对参考_碳变化(%)"] = t["相对参考_碳变化(%)"].round(2)
        t["相对参考_峰值变化(MW)"] = t["相对参考_峰值变化(MW)"].round(2)
    return t


def write_full_report(scenario_df: pd.DataFrame | None = None):
    master = pd.read_csv(RES_DIR / "comparison_master_table.csv")
    prop = METHOD_POLICIES["proposed"]
    if scenario_df is None and (RES_DIR / "scenario_proposed_metrics.csv").exists():
        scenario_df = pd.read_csv(RES_DIR / "scenario_proposed_metrics.csv")
    scen_tbl = _scenario_table(scenario_df) if scenario_df is not None and len(scenario_df) else None

    ref_row = master[master["方法"] == "Joint-Proposed"].iloc[0]
    base_row = master[master["方法"] == "Baseline"].iloc[0]

    lines = [
        "# 问题4 · 多区域算—储—电协同优化 — 完整结论报告\n",
        "---\n",
        "## 一、问题重述与建模目标\n",
        "在前三问基础上，建立**多区域算—储—电协同优化模型**，统一考虑：\n",
        "- **算力层**：跨区任务迁移、网络时延、任务异构性（实时推理/批推理/训练）\n",
        "- **电网层**：分时/碳联动电价、区域购售电边界、碳排放强度\n",
        "- **储能层**：分区储能充放电、新能源消纳、峰值净购削减\n",
        "- **资源层**：六区可用新能源时序与波动\n",
        "\n在以下**六目标**之间进行帕累托权衡：\n",
        "1. 系统净运行成本　2. 碳排放　3. 网络时延　4. 服务质量（SLA+等待）\n",
        "5. 新能源利用率　6. 区域峰值净购电\n",
        "\n---\n",
        "## 二、模型架构与算法\n",
        "### 2.1 双层协同结构\n",
        "| 层级 | 模块 | 方法 |\n|------|------|------|\n",
        "| **上层（算）** | 碳感知序贯调度 | Q2 TOPSIS + 边际能量归因 + 跨区迁移 |\n",
        "| **下层（储—电）** | 分区储能协同 | Q3 改进 LP：RE 替代网购充电 + 峰值削峰 |\n",
        "| **求解器** | 多目标搜索 | **MOEA/D** 分解进化 + 折中解选取 |\n",
        "\n### 2.2 能量平衡（赛题口径）\n",
        "```\n",
        "AI_IT_Load = Σ GPU_Demand × Overlap × GPU_Power\n",
        "IT_Load = NonAI + AI_IT； Total_Load = IT_Load × PUE\n",
        "GP + RE + DP = TL + CP + GS + Curt\n",
        "Carbon = GP × CI； Cost = GP×Price − GS×SellPrice\n",
        "```\n",
        "详见 `docs/papers/Q4.md` 能量口径。\n",
        "\n### 2.3 Joint-Proposed 推荐策略参数\n",
        f"| 参数 | 取值 | 含义 |\n|------|------|------|\n",
        f"| 算力权重 (cost/carbon/re/lat) | {prop.w_cost:.2f}/{prop.w_carbon:.2f}/{prop.w_renewable:.2f}/{prop.w_latency:.2f} | 成本/碳/新能源/时延 |\n",
        f"| 弃电惩罚权重 w_curtail | {prop.w_curtail:.2f} | 提升 RE 对齐 |\n",
        f"| 迁移权重 w_migration | {prop.w_migration:.2f} | 跨区协同 |\n",
        f"| 储能 gc_keep | {prop.gc_keep:.2f} | RE 替代网购充电保留比例 |\n",
        f"| 储能 peak_discharge | {prop.peak_discharge:.3f} | 峰值放电削峰强度 |\n",
        f"| 迁移门槛 mig_min_gain | {prop.mig_min_gain:.3f} | 边际收益阈值 |\n",
        f"| 迁移上限 | 150 次 | Q4 工程约束 |\n",
        "\n---\n",
        "## 三、消融对比实验（参考场景 Medium|TOU|Baseline）\n",
        "### 表1 八方法核心指标对比\n",
        master.drop(columns=["说明", "利用率提升(pp)", "弃电削减(pp)"], errors="ignore").to_markdown(index=False),
        "\n### 图1–7 可视化清单\n",
        "| 图号 | 文件 | 内容 |\n|------|------|------|\n",
        "| 图1 | `figures/01_master_comparison_bars.png` | 碳排/峰值/消纳三指标柱状 |\n",
        "| 图2 | `figures/02_improvement_vs_baseline.png` | 消融改善（三子图） |\n",
        "| 图3 | `figures/03_radar_five_methods.png` | 代表方法五维雷达 |\n",
        "| 图4 | `figures/04_migration_counts.png` | 跨区迁移次数 |\n",
        "| 图5 | `figures/05_improvement_heatmap.png` | 改善指标热力图 |\n",
        "| 图6 | `figures/06_hourly_netimport.png` | 末120h 系统净购对比 |\n",
        "| 图7 | `figures/07_regional_peak.png` | 六区峰值净购对比 |\n",
        "\n### 消融结论\n",
        f"1. **算力层单独**（Carbon-Aware）：碳减排 **{master.loc[master['方法']=='Carbon-Aware','碳减排(%)'].iloc[0]:.1f}%**，峰值削减 **{master.loc[master['方法']=='Carbon-Aware','峰值削减(%)'].iloc[0]:.1f}%**，迁移 **{int(master.loc[master['方法']=='Carbon-Aware','迁移次数'].iloc[0])}** 次；RE 利用率降至 ~64%（算力重调度优先低碳时段）。\n",
        f"2. **储能层单独**（Storage-Only）：碳减排 **{master.loc[master['方法']=='Storage-Only','碳减排(%)'].iloc[0]:.1f}%**，RE 利用率 **{master.loc[master['方法']=='Storage-Only','新能源利用率(%)'].iloc[0]:.2f}%**（高于基准），体现 RE 充电替代。\n",
        f"3. **联合协同**（Joint-Proposed）：碳减排 **{ref_row['碳减排(%)']:.1f}%**、峰值削减 **{ref_row['峰值削减(%)']:.1f}%**、RE **{ref_row['新能源利用率(%)']:.2f}%**、消纳提升 **+{ref_row['消纳提升(pp)']:.2f} pp**（相对 Carbon-Aware）、迁移 **{int(ref_row['迁移次数'])}** 次，**六指标综合最优**。\n",
        f"4. **阶梯性**：Uniform → Balanced → Migration → Proposed 碳减排分别为 "
        f"{master.loc[master['方法']=='Uniform-Joint','碳减排(%)'].iloc[0]:.1f}% → "
        f"{master.loc[master['方法']=='Balanced-Joint','碳减排(%)'].iloc[0]:.1f}% → "
        f"{master.loc[master['方法']=='Migration-Joint','碳减排(%)'].iloc[0]:.1f}% → "
        f"{ref_row['碳减排(%)']:.1f}%，验证联合策略设计合理。\n",
    ]

    if scen_tbl is not None:
        lines += [
            "\n---\n",
            "## 四、场景敏感性（Joint-Proposed · 场景自适应策略）\n",
            "### 表2 不同碳约束 / 电价 / 新能源场景\n",
            scen_tbl.to_markdown(index=False),
            "\n### 表2b 各场景自适应策略参数\n",
            _strategy_table(scenario_df).to_markdown(index=False),
            "\n### 图8–10 场景敏感性图\n",
            "| 图号 | 文件 | 内容 |\n|------|------|------|\n",
            "| 图8 | `figures/08_scenario_carbon_pricing.png` | 碳约束与电价机制 |\n",
            "| 图9 | `figures/09_scenario_renewable.png` | 新能源波动场景 |\n",
            "| 图10 | `figures/10_scenario_radar.png` | 场景多指标雷达 |\n",
            "\n### 场景结论\n",
        ]
        ref_s = scen_tbl[scen_tbl["场景标签"] == "参考"].iloc[0]
        for tag, note in [
            ("碳约束-严格", "硬约束 cap=65% 基线碳排，储能 w_carbon↑，购电替代 RE 充电更谨慎"),
            ("碳约束-宽松", "无硬碳上限，策略可更激进利用 RE 充电与跨区迁移"),
            ("电价-碳联动", "CI×Price 内生化后，西部低碳区迁移激励增强，批任务西迁更明显"),
            ("电价-均价", "峰谷价差消失，储能套利减弱，协同收益更多来自碳与 RE 对齐"),
            ("新能源-高波动", "RE 时序波动加剧，需提高 peak_discharge 与 w_curtail 保峰值与 QoS"),
            ("新能源-低供给", "RE 总量下降 28%，碳排与峰值压力上升，应限迁并优先本地消纳"),
        ]:
            sub = scen_tbl[scen_tbl["场景标签"] == tag]
            if len(sub):
                r = sub.iloc[0]
                delta_c = r.get("相对参考_碳变化(%)", 0)
                delta_p = r.get("相对参考_峰值变化(MW)", 0)
                lines.append(
                    f"- **{tag}**：碳排 {r['碳排放(tCO2)']:.0f} tCO₂（相对参考 "
                    f"{'+' if delta_c>=0 else ''}{delta_c:.1f}%），"
                    f"峰值 {r['区域峰值净购(MW)']:.1f} MW（Δ{delta_p:+.1f}），"
                    f"RE {r['新能源利用率']:.1f}%，较同场景 Baseline 碳减 {r['碳减排(%)']:.1f}%；{note}。\n"
                )

    lines += [
        "\n---\n",
        "## 五、任务迁移与分区策略\n",
        "### 表3 Joint-Proposed 主要迁移 OD（Top）\n",
    ]
    mig_path = RES_DIR / "migration_od_proposed.csv"
    if mig_path.exists():
        mig = pd.read_csv(mig_path).head(10)
        mig["源区"] = mig["SourceRegion"]
        mig["执行区"] = mig["ExecRegion"]
        lines.append(mig[["源区", "执行区", "Count"]].rename(columns={"Count": "任务数"}).to_markdown(index=False))
        lines += [
            "\n**规律**：西部算力/可再生能源富集区（D/E/F）向东部负荷中心（C）迁移批推理/训练任务，"
            "利用西部低 CI 与 RE 富集窗口，在时延可接受前提下降低系统碳排。\n",
        ]

    lines += [
        "\n---\n",
        "## 六、综合结论与运行建议\n",
        "### 6.1 核心结论\n",
        f"1. 所提 **Joint-Proposed**（MOEA/D 折中 + 算储联合）相对 Baseline："
        f"碳排放降低 **{ref_row['碳减排(%)']:.1f}%**（{base_row['碳排放(tCO2)']:.0f} → {ref_row['碳排放(tCO2)']:.0f} tCO₂），"
        f"区域峰值净购降低 **{ref_row['峰值削减(%)']:.1f}%**（{base_row['区域峰值净购(MW)']:.1f} → {ref_row['区域峰值净购(MW)']:.1f} MW）。\n",
        "2. **算力—储能缺一不可**：仅算力或仅储能均无法同时实现碳排、峰值与 RE 的协同最优；联合策略呈现清晰阶梯改善。\n",
        "3. **多目标权衡**：提高 w_renewable/w_curtail 可缓解算力重调度对 RE 的挤出；降低 gc_keep 强化 RE 充电替代，但需平衡 SOC 与峰值约束。\n",
        "4. **场景鲁棒性**：新能源高波动/低供给场景下，应动态提高储能削峰权重、收紧迁移门槛，必要时切换 Carbon_First 预设。\n",
        "\n### 6.2 运行建议（可落地）\n",
        "| 场景 | 建议策略 |\n|------|----------|\n",
        "| 日常 TOU 运行 | Joint-Proposed：w_re≈0.36，gc_keep≈0.80，迁移上限 150 |\n",
        "| 碳排考核期 | 提高 w_carbon 至 0.34，降低 mig_min_gain，西部承接更多训练负载 |\n",
        "| 新能源大发 | 提高 peak_discharge，优先 RE 充电替代网购 |\n",
        "| RE 短缺/极端波动 | 减少跨区迁移，本地消纳优先，储能保峰值 |\n",
        "| 电价碳联动 | 利用 CI×Price 信号，将批任务推向西部低联动价区 |\n",
        "\n### 6.3 产出文件索引\n",
        "| 类型 | 路径 |\n|------|------|\n",
        "| 对比主表 | `results/comparison_master_table.csv` |\n",
        "| 场景敏感性 | `results/scenario_proposed_metrics.csv` |\n",
        "| 逐时明细 | `results/hourly_proposed_method.csv` |\n",
        "| 迁移 OD | `results/migration_od_proposed.csv` |\n",
        "| 图表 | `figures/01–10_*.png` |\n",
        "| 能量公式 | `docs/papers/Q4.md` |\n",
        "\n---\n",
        "*报告由 `src/q4/report/final.py` 自动生成，算法实现见 `src/q4/`。*\n",
    ]

    out = RES_DIR / "Q4_完整结论报告.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {out}")
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-scenario", action="store_true")
    args = parser.parse_args()
    task_subset = 15000 if args.fast else None
    bundle = load_joint_bundle()
    scenario_df = None
    if not args.skip_scenario:
        print("[report] Joint-Proposed 场景敏感性 ...")
        scenario_df = run_proposed_scenario_slices(bundle, task_subset or 15000)
    write_full_report(scenario_df)
    from viz.pro import plot_all_viz, plot_scenario_figures
    master = pd.read_csv(RES_DIR / "comparison_master_table.csv")
    plot_all_viz(master)
    if scenario_df is not None:
        plot_scenario_figures(_scenario_table(scenario_df))
    from viz.axes import plot_all_scenario_axes
    plot_all_scenario_axes()
    print("[report] 完成。")


if __name__ == "__main__":
    main()
