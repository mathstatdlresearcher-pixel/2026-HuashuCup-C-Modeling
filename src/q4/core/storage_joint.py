# -*- coding: utf-8 -*-
"""问题4 · 分区储能协同."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from core.bridge import import_q3
from config import REGIONS, REGION_IDX

_opt = import_q3("optimizer")
_sm = import_q3("storage_model")
_q3d = import_q3("data")

Q3Data = _q3d.Q3Data
optimize_region_baseline_improved = _opt.optimize_region_baseline_improved
RegionOptResult = _opt.RegionOptResult
replay_dispatch = _sm.replay_dispatch
HourlyDispatch = _sm.HourlyDispatch

# 储能档位：adapt=负荷适配 | mild=温和 | joint=联合 | proposed=本文推荐
STORAGE_PROFILES = {
    "adapt": {"min_gc": 0.96, "max_peak": 0.015, "floor_gc": False},
    "mild": {"min_gc": 0.88, "max_peak": 0.035, "floor_gc": True},
    "joint": {"min_gc": 0.84, "max_peak": 0.042, "floor_gc": True},
    "proposed": {"min_gc": 0.78, "max_peak": 0.048, "floor_gc": True},
    "strict": {"min_gc": 0.58, "max_peak": 0.050, "floor_gc": True},
}


def _region_strategy_from_policy(gc_keep: float, peak_discharge: float, max_peak: float) -> dict:
    peak_discharge = min(peak_discharge, max_peak)
    west = {
        "RegionD": (gc_keep * 0.98, peak_discharge * 0.92),
        "RegionE": (gc_keep * 0.99, peak_discharge * 0.94),
        "RegionF": (gc_keep * 0.99, peak_discharge * 0.95),
    }
    out = {}
    for r in REGIONS:
        if r in west:
            out[r] = west[r]
        else:
            out[r] = (min(gc_keep * 1.01, 0.94), min(peak_discharge * 1.02, max_peak))
    return out


def optimize_storage_joint(
    q3_data: Q3Data,
    policy_gc_keep: float,
    policy_peak_discharge: float,
    w_carbon: float = 0.35,
    carbon_cap: Optional[float] = None,
    w_peak: float = 120.0,
    profile: str = "mild",
) -> Tuple[Dict[str, RegionOptResult], Dict[str, HourlyDispatch]]:
    cfg = STORAGE_PROFILES.get(profile, STORAGE_PROFILES["mild"])
    min_gc = float(cfg["min_gc"])
    max_peak = float(cfg["max_peak"])
    if cfg["floor_gc"]:
        policy_gc_keep = max(policy_gc_keep, min_gc)
    else:
        policy_gc_keep = max(policy_gc_keep, min_gc) if policy_gc_keep < min_gc else policy_gc_keep
    policy_peak_discharge = min(policy_peak_discharge, max_peak)

    strategy = _region_strategy_from_policy(policy_gc_keep, policy_peak_discharge, max_peak)
    results: Dict[str, RegionOptResult] = {}
    dispatches: Dict[str, HourlyDispatch] = {}

    for r in REGIONS:
        ri = REGION_IDX[r]
        gc, pk = strategy[r]
        res = optimize_region_baseline_improved(
            q3_data.regions[r], q3_data.storage, ri,
            gc_keep_ratio=gc, peak_discharge_ratio=pk,
            enable_gc_shift=True,
            enable_peak_shave=True,
            peak_shave_by_net_import=False,
        )
        res.region = r
        dispatches[r] = replay_dispatch(
            q3_data.regions[r], res.rc, res.gc, res.dp,
            q3_data.storage, ri, float(q3_data.storage.soc_init[ri]),
        )
        results[r] = res

    return results, dispatches


def storage_objective(
    dispatches: Dict[str, HourlyDispatch],
    w_carbon: float,
    w_peak: float,
    carbon_cap: Optional[float],
) -> float:
    total_cost = sum(float(d.net_cost.sum()) for d in dispatches.values())
    total_carbon = sum(float(d.carbon.sum()) for d in dispatches.values())
    peak_regional = max(float(d.net_import.max()) for d in dispatches.values())
    return float(total_cost + w_carbon * 1e6 * total_carbon + w_peak * peak_regional)
