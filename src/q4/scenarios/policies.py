# -*- coding: utf-8 -*-
"""问题4 · 场景自适应策略（表2 敏感性实验）."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from eval.compare import METHOD_POLICIES
from core.scheduler_bridge import PolicyVector

PROPOSED = METHOD_POLICIES["proposed"]


@dataclass
class ScenarioConfig:
    label: str
    carbon_name: str
    pricing_name: str
    re_name: str
    policy: PolicyVector
    storage_profile: str
    strategy: str


def _p(**kw) -> PolicyVector:
    base = dict(
        w_cost=PROPOSED.w_cost, w_carbon=PROPOSED.w_carbon,
        w_renewable=PROPOSED.w_renewable, w_latency=PROPOSED.w_latency,
        w_curtail=PROPOSED.w_curtail, w_migration=PROPOSED.w_migration,
        gc_keep=PROPOSED.gc_keep, peak_discharge=PROPOSED.peak_discharge,
        mig_min_gain=PROPOSED.mig_min_gain,
    )
    base.update(kw)
    return PolicyVector(**base)


SCENARIO_CONFIGS: List[ScenarioConfig] = [
    ScenarioConfig(
        "参考", "Medium", "TOU_Original", "Baseline",
        PROPOSED, "proposed",
        "MOEA/D折中：w_re↑+w_curtail↑，均衡六目标",
    ),
    ScenarioConfig(
        "碳约束-宽松", "Loose", "TOU_Original", "Baseline",
        _p(w_cost=0.20, w_carbon=0.16, w_renewable=0.42, w_curtail=0.18,
           w_migration=0.10, gc_keep=0.72, peak_discharge=0.048, mig_min_gain=0.016),
        "proposed",
        "无硬碳上限：强化RE消纳(w_re↑)+激进迁移，gc_keep↓",
    ),
    ScenarioConfig(
        "碳约束-严格", "Strict", "TOU_Original", "Baseline",
        _p(w_cost=0.10, w_carbon=0.44, w_renewable=0.22, w_curtail=0.10,
           w_migration=0.12, gc_keep=0.58, peak_discharge=0.048, mig_min_gain=0.007),
        "strict",
        "cap=65%基线：Carbon_First导向，w_carbon↑+gc↓+西迁强化",
    ),
    ScenarioConfig(
        "电价-均价", "Medium", "Flat_Average", "Baseline",
        _p(w_cost=0.40, w_carbon=0.18, w_renewable=0.26, w_curtail=0.08,
           w_migration=0.06, gc_keep=0.88, peak_discharge=0.026, mig_min_gain=0.024),
        "mild",
        "峰谷消失：w_cost↑+peak↓，弱化储能套利，保运行成本",
    ),
    ScenarioConfig(
        "电价-碳联动", "Medium", "Carbon_Linked", "Baseline",
        _p(w_cost=0.14, w_carbon=0.38, w_renewable=0.26, w_curtail=0.12,
           w_migration=0.16, gc_keep=0.66, peak_discharge=0.044, mig_min_gain=0.005),
        "joint",
        "CI×Price内生化：w_carbon↑+w_mig↑+mig门槛↓，批任务西迁",
    ),
    ScenarioConfig(
        "新能源-高波动", "Medium", "TOU_Original", "High_Volatility",
        _p(w_cost=0.18, w_carbon=0.20, w_renewable=0.30, w_curtail=0.20,
           w_migration=0.08, gc_keep=0.76, peak_discharge=0.048, mig_min_gain=0.014),
        "proposed",
        "REσ=28%：Peak_Shave导向，peak↑+w_curtail↑保峰值与QoS",
    ),
    ScenarioConfig(
        "新能源-低供给", "Medium", "TOU_Original", "Low_RE",
        _p(w_cost=0.12, w_carbon=0.46, w_renewable=0.24, w_curtail=0.10,
           w_migration=0.04, gc_keep=0.64, peak_discharge=0.046, mig_min_gain=0.030),
        "strict",
        "RE总量-28%：限迁(mig门槛↑)+本地消纳(gc↓)+Carbon_First",
    ),
]
