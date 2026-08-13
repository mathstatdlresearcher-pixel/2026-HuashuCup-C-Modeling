# -*- coding: utf-8 -*-
"""问题4 · 统一数据加载（复用 Q2/Q3 口径）."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict

import numpy as np
import pandas as pd

from core.bridge import import_q2, import_q3
from core.energy_model import compute_ai_it_load, compute_it_load
from config import N_HOURS, REGION_IDX, REGIONS

_q2_data = import_q2("data")
_q3_data = import_q3("data")

Infra = _q2_data.Infra
PowerCube = _q2_data.PowerCube
Q3Data = _q3_data.Q3Data
RegionSeries = _q3_data.RegionSeries

load_infra = _q2_data.load_infra
load_latency = _q2_data.load_latency
load_power_cube = _q2_data.load_power_cube
load_tasks = _q2_data.load_tasks
load_q3_data = _q3_data.load_q3_data


@dataclass
class JointBundle:
    infra: Infra
    lat: np.ndarray
    cube: PowerCube
    tasks: pd.DataFrame
    q3_base: Q3Data
    baseline_carbon_tCO2: float


def load_joint_bundle() -> JointBundle:
    infra = load_infra()
    lat = load_latency()
    cube = load_power_cube()
    tasks = load_tasks()
    q3_base = load_q3_data()
    bl_carbon = sum(float(q3_base.regions[r].baseline_carbon.sum()) for r in REGIONS)
    print(f"[q4-data] tasks={len(tasks):,}  baseline_carbon={bl_carbon:.1f} tCO2")
    return JointBundle(
        infra=infra, lat=lat, cube=cube, tasks=tasks,
        q3_base=q3_base, baseline_carbon_tCO2=bl_carbon,
    )


def build_q3_from_ai_load(
    q3_base: Q3Data,
    ai_it: np.ndarray,
    cube: PowerCube,
    pue: np.ndarray | None = None,
) -> Q3Data:
    """由 AI_IT_Load 构造 IT_Load / Total_Load 动态序列."""
    pue = pue if pue is not None else q3_base.pue
    regions: Dict[str, RegionSeries] = {}
    for r in REGIONS:
        ri = REGION_IDX[r]
        base = q3_base.regions[r]
        nonai = cube.nonai[:, ri]
        it = compute_it_load(nonai, ai_it[:, ri])
        fac = it * pue[ri]
        regions[r] = replace(
            base,
            it_load=np.asarray(it, float).copy(),
            fac_load=np.asarray(fac, float).copy(),
            renewable=cube.renewable[:, ri].copy(),
            price=cube.price[:, ri].copy(),
            sell_price=cube.sell_price[:, ri].copy(),
            carbon=cube.carbon[:, ri].copy(),
        )
    return Q3Data(pue=pue, storage=q3_base.storage, regions=regions, raw=q3_base.raw)


def ai_profile_from_schedule(sched: pd.DataFrame, infra: Infra, n_hours: int = N_HOURS) -> np.ndarray:
    """AI_IT_Load(r,t) — 赛题公式 (1)."""
    return compute_ai_it_load(sched, infra.power, n_hours)
