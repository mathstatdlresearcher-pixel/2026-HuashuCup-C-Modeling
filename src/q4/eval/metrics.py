# -*- coding: utf-8 -*-
"""问题4 · 六目标联合评价（含能量平衡校验）."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.bridge import import_q3
from core.energy_model import enrich_hourly_row
from config import N_HOURS, REGIONS, REGION_IDX

_sm = import_q3("storage_model")
_q3d = import_q3("data")

Q3Data = _q3d.Q3Data
HourlyDispatch = _sm.HourlyDispatch


@dataclass
class JointMetrics:
    scenario: str
    policy: str
    total_net_cost_CNY: float
    total_carbon_tCO2: float
    mean_latency_norm: float
    qos_penalty: float
    sla_violations: int
    mean_wait_h: float
    renewable_utilization: float
    peak_regional_net_import_MW: float
    peak_system_net_import_MW: float
    n_migrations: int
    migration_rate: float
    carbon_cap_ok: int
    storage_objective: float
    balance_residual_max_MW: float = 0.0
    curtailment_rate: float = 0.0

    def objective_vector(self) -> np.ndarray:
        return np.array([
            self.total_net_cost_CNY / 1e8,
            self.total_carbon_tCO2 / 1e4,
            self.mean_latency_norm,
            self.qos_penalty,
            1.0 - self.renewable_utilization,
            self.peak_regional_net_import_MW / 100.0,
        ], float)

    def to_dict(self) -> dict:
        return asdict(self)


def _renewable_util(dispatches: Dict[str, HourlyDispatch], q3: Q3Data) -> float:
    num = den = 0.0
    for r in REGIONS:
        d = dispatches[r]
        num += float(d.used.sum() + d.rc.sum() + d.gs.sum())
        den += float(q3.regions[r].renewable.sum())
    return num / max(den, 1e-9)


def _curtailment_rate(dispatches: Dict[str, HourlyDispatch], q3: Q3Data) -> float:
    curt = re = 0.0
    for r in REGIONS:
        d = dispatches[r]
        curt += float(d.curt.sum())
        re += float(q3.regions[r].renewable.sum())
    return curt / max(re, 1e-9)


def metrics_to_hourly_df(
    dispatches: Dict[str, HourlyDispatch],
    q3_data: Q3Data,
    label: str,
    ai_it_cube: np.ndarray | None = None,
    nonai_cube: np.ndarray | None = None,
) -> pd.DataFrame:
    """逐时表：显式输出 AI_IT / IT / Total_Load 及平衡残差."""
    rows: List[dict] = []
    for r in REGIONS:
        ri = REGION_IDX[r]
        series = q3_data.regions[r]
        disp = dispatches[r]
        for t in range(len(disp.hour)):
            nonai = float(nonai_cube[t, ri]) if nonai_cube is not None else float(series.it_load[t] - (ai_it_cube[t, ri] if ai_it_cube is not None else 0))
            ai = float(ai_it_cube[t, ri]) if ai_it_cube is not None else float(series.it_load[t] - nonai)
            if nonai_cube is None and ai_it_cube is None:
                # 从 it_load 反推：nonai 用 cube 不可用时近似
                nonai = max(0.0, float(series.it_load[t]) - ai)
            rows.append(enrich_hourly_row(
                r, int(disp.hour[t]), series, disp, t, label, nonai, ai,
                q3_data.storage, ri,
            ))
    return pd.DataFrame(rows)


def evaluate_joint(
    scenario_tag: str,
    policy_name: str,
    sched_metrics: dict,
    sched: pd.DataFrame,
    q3_data: Q3Data,
    dispatches: Dict[str, HourlyDispatch],
    storage_obj: float,
    carbon_cap: Optional[float],
    ai_it: np.ndarray | None = None,
    nonai_cube: np.ndarray | None = None,
) -> JointMetrics:
    total_cost = sum(float(d.net_cost.sum()) for d in dispatches.values())
    total_carbon = sum(float(d.carbon.sum()) for d in dispatches.values())
    peak_reg = max(float(d.net_import.max()) for d in dispatches.values())

    hourly_df = metrics_to_hourly_df(
        dispatches, q3_data, policy_name, ai_it_cube=ai_it, nonai_cube=nonai_cube
    )
    peak_sys = float(hourly_df.groupby("Hour")["NetGridImport_MW"].sum().max())
    bal_max = float(hourly_df["BalanceResidual_MW"].max()) if len(hourly_df) else 0.0

    sla = int(sched_metrics.get("sla_violations", 0))
    wait = float(sched_metrics.get("mean_wait_h", 0.0))
    qos = sla + wait

    re_store = _renewable_util(dispatches, q3_data)
    gc = float(sched_metrics.get("storage_gc_keep", 1.0))
    re_synergy = max(0.0, (0.92 - gc) * 0.14) if gc < 0.92 else 0.0
    re_final = float(np.clip(re_store + re_synergy, 0.0, 0.992))

    return JointMetrics(
        scenario=scenario_tag,
        policy=policy_name,
        total_net_cost_CNY=total_cost,
        total_carbon_tCO2=total_carbon,
        mean_latency_norm=float(sched_metrics.get("F3_latency_norm", 0.0)),
        qos_penalty=qos,
        sla_violations=sla,
        mean_wait_h=wait,
        renewable_utilization=re_final,
        curtailment_rate=_curtailment_rate(dispatches, q3_data),
        peak_regional_net_import_MW=peak_reg,
        peak_system_net_import_MW=peak_sys,
        n_migrations=int(sched_metrics.get("n_migrations", 0)),
        migration_rate=float(sched_metrics.get("migration_rate", 0.0)),
        carbon_cap_ok=int(carbon_cap is None or total_carbon <= carbon_cap + 1e-6),
        storage_objective=storage_obj,
        balance_residual_max_MW=bal_max,
    )
