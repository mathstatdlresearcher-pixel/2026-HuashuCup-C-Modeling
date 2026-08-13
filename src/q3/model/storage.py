# -*- coding: utf-8 -*-
"""SOC 动力学与逐时结算回放."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from config import N_HOURS
from data import Q3Data, RegionSeries, StorageParams
from energy import settle_hour


@dataclass
class HourlyDispatch:
    hour: np.ndarray
    used: np.ndarray
    rc: np.ndarray
    gc: np.ndarray
    dp: np.ndarray
    cp: np.ndarray
    gs: np.ndarray
    curt: np.ndarray
    gp: np.ndarray
    net_import: np.ndarray
    soc: np.ndarray  # 时段末 SOC，长度 T
    buy_cost: np.ndarray
    sell_rev: np.ndarray
    net_cost: np.ndarray
    carbon: np.ndarray


def soc_step(soc: float, cp: float, dp: float, sp: StorageParams, ri: int) -> float:
    soc_next = soc + sp.eta_charge[ri] * cp - dp / sp.eta_discharge[ri]
    return float(np.clip(soc_next, sp.soc_min[ri], sp.capacity[ri]))


def replay_dispatch(
    series: RegionSeries,
    rc: np.ndarray,
    gc: np.ndarray,
    dp: np.ndarray,
    storage: StorageParams,
    ri: int,
    soc0: float,
) -> HourlyDispatch:
    T = len(series.hour)
    used = np.zeros(T)
    gs = np.zeros(T)
    curt = np.zeros(T)
    gp = np.zeros(T)
    net = np.zeros(T)
    cp = rc + gc
    soc = np.zeros(T)
    buy = np.zeros(T)
    sell = np.zeros(T)
    cost = np.zeros(T)
    carbon = np.zeros(T)

    state = soc0
    for t in range(T):
        st = settle_hour(
            series.fac_load[t],
            series.renewable[t],
            series.price[t],
            series.sell_price[t],
            series.carbon[t],
            storage.sell_limit[ri],
            storage.max_import[ri],
            discharge=dp[t],
            renewable_charge=rc[t],
            grid_charge=gc[t],
        )
        used[t] = st["UsedRenewable_MW"]
        gs[t] = st["GridSell_MW"]
        curt[t] = st["Curtailment_MW"]
        gp[t] = st["GridPurchase_MW"]
        net[t] = st["NetGridImport_MW"]
        buy[t] = st["BuyCost_CNY"]
        sell[t] = st["SellRev_CNY"]
        cost[t] = st["Cost_CNY"]
        carbon[t] = st["CarbonEmission_tCO2"]
        state = soc_step(state, cp[t], dp[t], storage, ri)
        soc[t] = state

    return HourlyDispatch(
        hour=series.hour.copy(),
        used=used,
        rc=rc,
        gc=gc,
        dp=dp,
        cp=cp,
        gs=gs,
        curt=curt,
        gp=gp,
        net_import=net,
        soc=soc,
        buy_cost=buy,
        sell_rev=sell,
        net_cost=cost,
        carbon=carbon,
    )


def replay_baseline_region(series: RegionSeries, storage: StorageParams, ri: int, soc0: float) -> HourlyDispatch:
    return replay_dispatch(series, series.baseline_rc, series.baseline_gc, series.baseline_dp, storage, ri, soc0)


def dispatch_to_rows(region: str, disp: HourlyDispatch, series: RegionSeries, label: str) -> List[dict]:
    rows = []
    for t in range(len(disp.hour)):
        rows.append(
            {
                "Method": label,
                "Region": region,
                "Hour": int(disp.hour[t]),
                "IT_Load_MW": float(series.it_load[t]),
                "Total_Load_MW": float(series.fac_load[t]),
                "AvailableRenewable_MW": float(series.renewable[t]),
                "UsedRenewable_MW": float(disp.used[t]),
                "RenewableCharge_MW": float(disp.rc[t]),
                "GridCharge_MW": float(disp.gc[t]),
                "ChargePower_MW": float(disp.cp[t]),
                "DischargePower_MW": float(disp.dp[t]),
                "GridSell_MW": float(disp.gs[t]),
                "Curtailment_MW": float(disp.curt[t]),
                "GridPurchase_MW": float(disp.gp[t]),
                "NetGridImport_MW": float(disp.net_import[t]),
                "SOC_MWh": float(disp.soc[t]),
                "Price": float(series.price[t]),
                "SellPrice": float(series.sell_price[t]),
                "CarbonIntensity": float(series.carbon[t]),
                "BuyCost_CNY": float(disp.buy_cost[t]),
                "SellRev_CNY": float(disp.sell_rev[t]),
                "Cost_CNY": float(disp.net_cost[t]),
                "CarbonEmission_tCO2": float(disp.carbon[t]),
            }
        )
    return rows


def verify_soc_trajectory(disp: HourlyDispatch, storage: StorageParams, ri: int, soc0: float) -> float:
    """返回 SOC 动力学最大残差 (MWh)。"""
    state = soc0
    err = 0.0
    for t in range(len(disp.hour)):
        state = soc_step(state, disp.cp[t], disp.dp[t], storage, ri)
        err = max(err, abs(state - disp.soc[t]))
    return err
