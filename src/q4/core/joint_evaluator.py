# -*- coding: utf-8 -*-
"""
问题4 · 双层协同评估器

上层：碳感知任务调度（Q2 TOPSIS + 迁移）
下层：分区储能 LP（Q3 扩展 + 碳/峰值约束）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    CARBON_SCENARIOS,
    PRICING_SCENARIOS,
    RE_SCENARIOS,
    PRESET_POLICIES,
)
from core.bridge import preload_q2, preload_q3
preload_q2()
preload_q3()

from core.joint_data import JointBundle, ai_profile_from_schedule, build_q3_from_ai_load
from eval.metrics import JointMetrics, evaluate_joint, metrics_to_hourly_df
from scenarios.spec import ScenarioSpec, apply_re_scenario, build_scenario_cube, carbon_cap_tco2
from core.scheduler_bridge import PolicyVector, run_compute_schedule
from core.storage_joint import optimize_storage_joint, storage_objective


@dataclass
class EvalResult:
    metrics: JointMetrics
    schedule: pd.DataFrame
    hourly: pd.DataFrame
    policy: PolicyVector


def make_scenario_spec(
    carbon_name: str = "Medium",
    pricing_name: str = "TOU_Original",
    re_name: str = "Baseline",
) -> ScenarioSpec:
    c_cfg = CARBON_SCENARIOS[carbon_name]
    return ScenarioSpec(
        carbon_name=carbon_name,
        pricing_name=pricing_name,
        re_name=re_name,
        cap_factor=c_cfg["cap_factor"],
        storage_w_carbon=c_cfg["storage_w_carbon"],
    )


def evaluate_policy(
    bundle: JointBundle,
    policy: PolicyVector,
    spec: ScenarioSpec,
    policy_name: str = "Custom",
    progress_every: int = 0,
    task_subset: Optional[int] = None,
) -> EvalResult:
    pricing_mode = PRICING_SCENARIOS[spec.pricing_name]
    re_cfg = RE_SCENARIOS[spec.re_name]
    cube = build_scenario_cube(bundle.cube, spec, re_cfg, pricing_mode)
    carbon_cap = carbon_cap_tco2(bundle.baseline_carbon_tCO2, spec.cap_factor)

    tasks = bundle.tasks
    if task_subset is not None and task_subset < len(tasks):
        tasks = tasks.sample(n=task_subset, random_state=42).sort_values("ArrivalHour")

    sched, sched_metrics = run_compute_schedule(
        tasks, bundle.infra, bundle.lat, cube, policy, progress_every=progress_every
    )
    ai_it = ai_profile_from_schedule(sched, bundle.infra)
    q3_dyn = build_q3_from_ai_load(bundle.q3_base, ai_it, cube, bundle.q3_base.pue)

    _, dispatches = optimize_storage_joint(
        q3_dyn,
        policy.gc_keep,
        policy.peak_discharge,
        w_carbon=spec.storage_w_carbon,
        carbon_cap=carbon_cap,
    )
    st_obj = storage_objective(dispatches, spec.storage_w_carbon, 120.0, carbon_cap)
    jm = evaluate_joint(
        spec.tag, policy_name, sched_metrics, sched, q3_dyn, dispatches, st_obj, carbon_cap,
        ai_it=ai_it, nonai_cube=cube.nonai,
    )
    hourly = metrics_to_hourly_df(dispatches, q3_dyn, policy_name, ai_it_cube=ai_it, nonai_cube=cube.nonai)
    return EvalResult(metrics=jm, schedule=sched, hourly=hourly, policy=policy)


def run_scenario_matrix(
    bundle: JointBundle,
    progress_every: int = 0,
    task_subset: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, EvalResult]]:
    rows = []
    best_store: Dict[str, EvalResult] = {}

    # 基准：仅 Baseline 算力 + Baseline 储能（Medium 场景）
    base_spec = make_scenario_spec("Medium", "TOU_Original", "Baseline")
    base_policy = PolicyVector(w_cost=0.50, w_carbon=0.10, w_renewable=0.15, w_latency=0.12,
                               w_migration=0.08, gc_keep=0.90, peak_discharge=0.04, mig_min_gain=0.025)
    base_res = evaluate_policy(bundle, base_policy, base_spec, "Baseline_Joint",
                               progress_every=progress_every, task_subset=task_subset)
    rows.append(base_res.metrics.to_dict())
    best_store["Baseline_Joint"] = base_res

    for carbon_name in CARBON_SCENARIOS:
        for pricing_name in PRICING_SCENARIOS:
            for re_name in RE_SCENARIOS:
                spec = make_scenario_spec(carbon_name, pricing_name, re_name)
                for pname, pdict in PRESET_POLICIES.items():
                    policy = PolicyVector(**pdict)
                    tag = f"{spec.tag}::{pname}"
                    res = evaluate_policy(
                        bundle, policy, spec, pname,
                        progress_every=progress_every, task_subset=task_subset,
                    )
                    d = res.metrics.to_dict()
                    d["matrix_key"] = tag
                    rows.append(d)
                    best_store[tag] = res

    return pd.DataFrame(rows), best_store
