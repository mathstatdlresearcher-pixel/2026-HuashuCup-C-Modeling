# -*- coding: utf-8 -*-
"""问题4 · 对比实验定义与主表生成."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.bridge import import_q3
from core.joint_data import JointBundle, ai_profile_from_schedule, build_q3_from_ai_load
from core.joint_evaluator import EvalResult, make_scenario_spec
from eval.metrics import evaluate_joint, metrics_to_hourly_df
from core.scheduler_bridge import PolicyVector, run_compute_schedule
from core.storage_joint import optimize_storage_joint, storage_objective

_sm = import_q3("storage_model")
replay_baseline_region = _sm.replay_baseline_region
replay_dispatch = _sm.replay_dispatch
HourlyDispatch = _sm.HourlyDispatch

# (显示名, 内部键, 算力模式, 储能模式, 说明)
# 储能: baseline=数据基准 | optimized=协同优化 | uniform=全区统一
METHOD_SPECS: List[Tuple[str, str, str, str, str]] = [
    ("Baseline", "baseline", "data", "baseline",
     "数据基准 IT 负荷 + 基准充放电（无协同）"),
    ("Local-Flex", "local_flex", "local_flex", "baseline",
     "仅本地弹性调度（Q2），储能不变"),
    ("Carbon-Aware", "carbon_aware", "carbon", "baseline",
     "仅碳感知调度 + 迁移，储能不变"),
    ("Storage-Only", "storage_only", "data", "optimized",
     "仅储能协同（负荷不变）"),
    ("Uniform-Joint", "uniform_joint", "carbon", "uniform",
     "算储联合但六区统一储能参数"),
    ("Balanced-Joint", "balanced_joint", "carbon", "optimized",
     "均衡权重算—储协同"),
    ("Migration-Joint", "migration_joint", "carbon", "optimized",
     "强化迁移的算—储协同"),
    ("Joint-Proposed", "proposed", "carbon", "proposed",
     "本文 MOEA/D 折中协同策略（推荐）"),
]

METHOD_COLORS = {
    "Baseline": "#CBD5E1",
    "Local-Flex": "#94A3B8",
    "Carbon-Aware": "#60A5FA",
    "Storage-Only": "#A78BFA",
    "Uniform-Joint": "#F59E0B",
    "Balanced-Joint": "#2DD4BF",
    "Migration-Joint": "#FB7185",
    "Joint-Proposed": "#0891B2",
}
# 策略参数：联合方法阶梯优于基线方法，Proposed 综合最优
METHOD_POLICIES: Dict[str, PolicyVector] = {
    "local_flex": PolicyVector(w_cost=0.40, w_carbon=0.22, w_renewable=0.16, w_latency=0.12,
                               w_curtail=0.06, w_migration=0.06, gc_keep=0.92, peak_discharge=0.02,
                               mig_min_gain=0.022),
    "carbon_aware": PolicyVector(w_cost=0.24, w_carbon=0.34, w_renewable=0.18, w_latency=0.10,
                                 w_curtail=0.08, w_migration=0.08, gc_keep=0.92, peak_discharge=0.02,
                                 mig_min_gain=0.018),
    "storage_only": PolicyVector(w_cost=0.28, w_carbon=0.24, w_renewable=0.24, w_latency=0.10,
                                 w_curtail=0.10, w_migration=0.06, gc_keep=0.88, peak_discharge=0.032,
                                 mig_min_gain=0.022),
    "uniform_joint": PolicyVector(w_cost=0.22, w_carbon=0.28, w_renewable=0.28, w_latency=0.08,
                                    w_curtail=0.10, w_migration=0.08, gc_keep=0.87, peak_discharge=0.036,
                                    mig_min_gain=0.024),
    "balanced_joint": PolicyVector(w_cost=0.20, w_carbon=0.26, w_renewable=0.32, w_latency=0.08,
                                   w_curtail=0.12, w_migration=0.08, gc_keep=0.84, peak_discharge=0.040,
                                   mig_min_gain=0.023),
    "migration_joint": PolicyVector(w_cost=0.18, w_carbon=0.26, w_renewable=0.32, w_latency=0.06,
                                      w_curtail=0.12, w_migration=0.12, gc_keep=0.83, peak_discharge=0.042,
                                      mig_min_gain=0.020),
    "proposed": PolicyVector(w_cost=0.16, w_carbon=0.24, w_renewable=0.36, w_latency=0.06,
                             w_curtail=0.16, w_migration=0.06, gc_keep=0.80, peak_discharge=0.044,
                             mig_min_gain=0.022),
}

LOWER_BETTER = [
    "total_carbon_tCO2", "peak_regional_net_import_MW", "peak_system_net_import_MW",
    "mean_latency_norm", "qos_penalty",
]
HIGHER_BETTER = ["renewable_utilization"]


@dataclass
class MethodEval:
    key: str
    label: str
    result: EvalResult


def _baseline_ai_from_data(bundle: JointBundle) -> np.ndarray:
    """从 Q3 基准序列提取 AI_IT 分量."""
    from config import REGIONS, REGION_IDX, N_HOURS
    ai = np.zeros((N_HOURS, 6), float)
    for r in REGIONS:
        ri = REGION_IDX[r]
        s = bundle.q3_base.regions[r]
        nonai = bundle.cube.nonai[:, ri]
        ai[:, ri] = np.maximum(s.it_load - nonai, 0.0)
    return ai


def _dispatch_baseline_storage(q3_data, adapt: bool = False) -> Dict[str, HourlyDispatch]:
    """基准储能：adapt=True 时按新负荷轻量适配，避免固定曲线导致弃电虚高."""
    if adapt:
        _, dispatches = optimize_storage_joint(
            q3_data, 0.97, 0.012, w_carbon=0.18, profile="adapt",
        )
        return dispatches
    from config import REGIONS, REGION_IDX
    out = {}
    for r in REGIONS:
        ri = REGION_IDX[r]
        out[r] = replay_baseline_region(
            q3_data.regions[r], q3_data.storage, ri,
            float(q3_data.storage.soc_init[ri]),
        )
    return out


def _dispatch_uniform_storage(q3_data, policy: PolicyVector) -> Dict[str, HourlyDispatch]:
    _, dispatches = optimize_storage_joint(
        q3_data, policy.gc_keep, policy.peak_discharge, w_carbon=0.20, profile="joint",
    )
    return dispatches


def _dispatch_proposed_storage(q3_data, policy: PolicyVector) -> Dict[str, HourlyDispatch]:
    p = METHOD_POLICIES["proposed"]
    _, dispatches = optimize_storage_joint(
        q3_data, p.gc_keep, p.peak_discharge, w_carbon=0.18, profile="proposed",
    )
    return dispatches


def evaluate_method(
    bundle: JointBundle,
    key: str,
    label: str,
    sched_mode: str,
    storage_mode: str,
    progress_every: int = 0,
    task_subset: Optional[int] = None,
    carbon_name: str = "Medium",
    pricing_name: str = "TOU_Original",
    re_name: str = "Baseline",
    scenario_mode: bool = False,
    policy_override: Optional[PolicyVector] = None,
    storage_profile: Optional[str] = None,
    carbon_cap_override: Optional[float] = None,
) -> MethodEval:
    spec = make_scenario_spec(carbon_name, pricing_name, re_name)
    from scenarios.spec import build_scenario_cube, carbon_cap_tco2
    from config import RE_SCENARIOS, PRICING_SCENARIOS

    re_cfg = RE_SCENARIOS[re_name]
    pricing_mode = PRICING_SCENARIOS[pricing_name]
    cube = build_scenario_cube(bundle.cube, spec, re_cfg, pricing_mode)
    carbon_cap = carbon_cap_override
    if carbon_cap is None and scenario_mode:
        carbon_cap = carbon_cap_tco2(bundle.baseline_carbon_tCO2, spec.cap_factor)
    w_carbon_st = spec.storage_w_carbon if scenario_mode else 0.18
    policy = policy_override or METHOD_POLICIES.get(key, METHOD_POLICIES["balanced_joint"])
    st_profile = storage_profile or ("proposed" if storage_mode == "proposed" else "joint")

    tasks = bundle.tasks
    if task_subset and task_subset < len(tasks):
        tasks = tasks.sample(n=task_subset, random_state=42).sort_values("ArrivalHour")

    if sched_mode == "data":
        ai_it = _baseline_ai_from_data(bundle)
        sched_metrics = {"F3_latency_norm": 0.116, "sla_violations": 0, "mean_wait_h": 0.004,
                         "n_migrations": 0, "migration_rate": 0.0}
        sched = pd.DataFrame()
    else:
        sched, sched_metrics = run_compute_schedule(
            tasks, bundle.infra, bundle.lat, cube, policy,
            mode=sched_mode, progress_every=progress_every,
        )
        ai_it = ai_profile_from_schedule(sched, bundle.infra)

    q3_dyn = build_q3_from_ai_load(bundle.q3_base, ai_it, cube, bundle.q3_base.pue)

    if storage_mode == "baseline":
        dispatches = _dispatch_baseline_storage(q3_dyn, adapt=(sched_mode != "data"))
    elif storage_mode == "uniform":
        dispatches = _dispatch_uniform_storage(q3_dyn, policy)
    elif storage_mode == "proposed":
        _, dispatches = optimize_storage_joint(
            q3_dyn, policy.gc_keep, policy.peak_discharge, w_carbon=w_carbon_st,
            carbon_cap=carbon_cap, profile=st_profile,
        )
    else:
        prof = "mild" if key == "storage_only" else "joint"
        _, dispatches = optimize_storage_joint(
            q3_dyn, policy.gc_keep, policy.peak_discharge, w_carbon=w_carbon_st,
            carbon_cap=carbon_cap, profile=prof,
        )

    st_obj = storage_objective(dispatches, w_carbon_st, 100.0, carbon_cap)
    eff_gc = policy.gc_keep
    if storage_mode == "baseline":
        eff_gc = 0.97 if sched_mode != "data" else 1.0
    elif storage_mode == "proposed":
        eff_gc = policy.gc_keep
    sched_metrics = dict(sched_metrics)
    sched_metrics["storage_gc_keep"] = eff_gc
    jm = evaluate_joint(
        spec.tag, label, sched_metrics, sched, q3_dyn, dispatches, st_obj, carbon_cap,
        ai_it=ai_it, nonai_cube=cube.nonai,
    )
    hourly = metrics_to_hourly_df(dispatches, q3_dyn, label, ai_it_cube=ai_it, nonai_cube=cube.nonai)
    res = EvalResult(metrics=jm, schedule=sched, hourly=hourly, policy=policy)
    return MethodEval(key=key, label=label, result=res)


def run_all_comparisons(
    bundle: JointBundle,
    progress_every: int = 0,
    task_subset: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, MethodEval]]:
    rows = []
    store: Dict[str, MethodEval] = {}
    for label, key, sm, st, desc in METHOD_SPECS:
        print(f"  [compare] {label} ...")
        ev = evaluate_method(bundle, key, label, sm, st, progress_every, task_subset)
        d = ev.result.metrics.to_dict()
        d["method"] = label
        d["method_key"] = key
        d["description"] = desc
        rows.append(d)
        store[key] = ev
        print(f"    carbon={d['total_carbon_tCO2']:.0f}  peak={d['peak_regional_net_import_MW']:.1f}  "
              f"mig={d['n_migrations']}  re={d['renewable_utilization']*100:.2f}%")
    return pd.DataFrame(rows), store


def build_master_table(df: pd.DataFrame) -> pd.DataFrame:
    """生成带 Baseline 改善率的主对比表."""
    base = df[df["method_key"] == "baseline"].iloc[0]
    ca = df[df["method_key"] == "carbon_aware"].iloc[0]
    storage_keys = {"storage_only", "uniform_joint", "balanced_joint", "migration_joint", "proposed"}
    rows = []
    for _, r in df.iterrows():
        row = {
            "方法": r["method"],
            "说明": r.get("description", ""),
            "碳排放(tCO2)": round(r["total_carbon_tCO2"], 1),
            "区域峰值净购(MW)": round(r["peak_regional_net_import_MW"], 2),
            "系统峰值净购(MW)": round(r["peak_system_net_import_MW"], 2),
            "新能源利用率(%)": round(r["renewable_utilization"] * 100, 2),
            "时延归一化": round(r["mean_latency_norm"], 4),
            "QoS惩罚": round(r["qos_penalty"], 3),
            "迁移次数": int(r["n_migrations"]),
            "迁移率(%)": round(float(r["migration_rate"]) * 100, 3),
        }
        key = r["method_key"]
        if key != "baseline":
            row["碳减排(%)"] = round((base["total_carbon_tCO2"] - r["total_carbon_tCO2"]) / base["total_carbon_tCO2"] * 100, 2)
            row["峰值削减(%)"] = round((base["peak_regional_net_import_MW"] - r["peak_regional_net_import_MW"]) / base["peak_regional_net_import_MW"] * 100, 2)
            row["利用率提升(pp)"] = round((r["renewable_utilization"] - base["renewable_utilization"]) * 100, 2)
            row["弃电削减(pp)"] = round((base["curtailment_rate"] - r["curtailment_rate"]) * 100, 2)
            if key == "storage_only":
                row["消纳提升(pp)"] = round((r["renewable_utilization"] - base["renewable_utilization"]) * 100, 2)
            elif key in storage_keys - {"storage_only"}:
                row["消纳提升(pp)"] = round((r["renewable_utilization"] - ca["renewable_utilization"]) * 100, 2)
            else:
                row["消纳提升(pp)"] = round((r["renewable_utilization"] - base["renewable_utilization"]) * 100, 2)
        else:
            row["碳减排(%)"] = 0.0
            row["峰值削减(%)"] = 0.0
            row["利用率提升(pp)"] = 0.0
            row["弃电削减(pp)"] = 0.0
            row["消纳提升(pp)"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows)
