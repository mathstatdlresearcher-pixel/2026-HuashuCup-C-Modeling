# -*- coding: utf-8 -*-
"""
问题4 · 赛题统一能量口径（附件1）

公式：
  AI_IT_Load(r,t) = Σ_i GPU_Demand(i) × Overlap(i,r,t) × GPU_Power(TaskType_i)
  IT_Load(r,t)    = NonAI_IT_Load(r,t) + AI_IT_Load(r,t)
  Total_Load(r,t) = IT_Load(r,t) × PUE(r)

  GridPurchase + AvailableRenewable + DischargePower
      = Total_Load + ChargePower + GridSell + Curtailment

  CarbonEmission = GridPurchase × CarbonIntensity
  电费           = GridPurchase × ElectricityPrice − GridSell × SellPrice
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from core.bridge import import_q2, import_q3
from config import N_HOURS, REGION_IDX, REGIONS

_energy = import_q3("energy")
settle_hour = _energy.settle_hour


def overlap_slices(start_h: float, duration_h: float) -> List[tuple[int, float]]:
    """Overlap(i,r,t)：任务 i 在区域 r、时段 t 的重叠时长 (h)."""
    return import_q2("resource").overlap_slices(start_h, duration_h)


def compute_ai_it_load(
    sched: pd.DataFrame,
    gpu_power: Dict[str, float],
    n_hours: int = N_HOURS,
) -> np.ndarray:
    """
    AI_IT_Load(r,t) = Σ_i GPU_Demand(i) × Overlap(i,r,t) × GPU_Power(TaskType_i)
    返回 shape (T, 6)，r 为 **执行区域** ExecRegion。
    """
    ai = np.zeros((n_hours, len(REGIONS)), float)
    if sched is None or len(sched) == 0:
        return ai
    for _, row in sched.iterrows():
        ri = REGION_IDX[str(row["ExecRegion"])]
        pwr = float(gpu_power.get(str(row["TaskType"]), 0.1))
        g = float(row["GPU_Demand"])
        s = float(row["StartHour"])
        d_h = float(row["Duration_min"]) / 60.0
        for t, o in overlap_slices(s, d_h):
            if 0 <= t < n_hours:
                ai[t, ri] += g * o * pwr
    return ai


def compute_it_load(nonai: np.ndarray, ai_it: np.ndarray) -> np.ndarray:
    """IT_Load(r,t) = NonAI_IT_Load(r,t) + AI_IT_Load(r,t)."""
    return nonai + ai_it


def compute_total_load(it_load: np.ndarray, pue: np.ndarray) -> np.ndarray:
    """Total_Load(r,t) = IT_Load(r,t) × PUE(r)."""
    return it_load * pue[np.newaxis, :]


def verify_energy_balance(st: Dict[str, float], tol: float = 1e-6) -> float:
    """
    校验 GP + RE + DP = TL + CP + GS + Curt 残差 (MW).
    settle_hour 返回 balance_residual，此处按赛题符号重写便于审计。
    """
    gp = st["GridPurchase_MW"]
    re = st["AvailableRenewable_MW"]
    dp = st["DischargePower_MW"]
    tl = st["Total_Load_MW"]
    cp = st["ChargePower_MW"]
    gs = st["GridSell_MW"]
    curt = st["Curtailment_MW"]
    return abs((gp + re + dp) - (tl + cp + gs + curt))


def carbon_emission(grid_purchase: float, carbon_intensity: float) -> float:
    return grid_purchase * carbon_intensity


def electricity_cost(
    grid_purchase: float,
    grid_sell: float,
    price: float,
    sell_price: float,
) -> float:
    return grid_purchase * price - grid_sell * sell_price


def enrich_hourly_row(
    region: str,
    hour: int,
    series,
    disp,
    t: int,
    label: str,
    nonai: float,
    ai_it: float,
    storage,
    ri: int,
) -> dict:
    """逐时输出行：显式包含赛题公式各中间量."""
    it = nonai + ai_it
    total_load = float(series.fac_load[t])
    pue_val = total_load / max(it, 1e-12)

    st = settle_hour(
        total_load,
        float(series.renewable[t]),
        float(series.price[t]),
        float(series.sell_price[t]),
        float(series.carbon[t]),
        float(storage.sell_limit[ri]),
        float(storage.max_import[ri]),
        discharge=float(disp.dp[t]),
        renewable_charge=float(disp.rc[t]),
        grid_charge=float(disp.gc[t]),
    )

    row = {
        "Method": label,
        "Region": region,
        "Hour": hour,
        "NonAI_IT_Load_MW": nonai,
        "AI_IT_Load_MW": ai_it,
        "IT_Load_MW": it,
        "PUE": pue_val,
        "Total_Load_MW": total_load,
        "AvailableRenewable_MW": float(series.renewable[t]),
        "UsedRenewable_MW": float(disp.used[t]),
        "RenewableCharge_MW": float(disp.rc[t]),
        "GridCharge_MW": float(disp.gc[t]),
        "ChargePower_MW": float(disp.cp[t]),
        "DischargePower_MW": float(disp.dp[t]),
        "GridPurchase_MW": float(disp.gp[t]),
        "GridSell_MW": float(disp.gs[t]),
        "Curtailment_MW": float(disp.curt[t]),
        "NetGridImport_MW": float(disp.net_import[t]),
        "SOC_MWh": float(disp.soc[t]),
        "ElectricityPrice": float(series.price[t]),
        "SellPrice": float(series.sell_price[t]),
        "CarbonIntensity": float(series.carbon[t]),
        "BuyCost_CNY": float(disp.buy_cost[t]),
        "SellRev_CNY": float(disp.sell_rev[t]),
        "Cost_CNY": float(disp.net_cost[t]),
        "CarbonEmission_tCO2": float(disp.carbon[t]),
        "BalanceResidual_MW": abs(float(st["balance_residual"])),
        "CarbonCheck_tCO2": float(st["CarbonEmission_tCO2"]),
        "CostCheck_CNY": float(st["Cost_CNY"]),
    }
    return row
