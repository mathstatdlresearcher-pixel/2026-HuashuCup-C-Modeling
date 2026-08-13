# -*- coding: utf-8 -*-
"""问题3 数据加载：给定 IT 负荷 + 储能参数 + 电力立方体."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from config import DATA_DIR, N_HOURS, REGION_IDX, REGIONS


@dataclass
class StorageParams:
    capacity: np.ndarray
    soc_min: np.ndarray
    soc_init: np.ndarray
    max_charge: np.ndarray
    max_discharge: np.ndarray
    eta_charge: np.ndarray
    eta_discharge: np.ndarray
    sell_limit: np.ndarray
    max_import: np.ndarray


@dataclass
class RegionSeries:
    """单区域逐时序列 (长度 N_HOURS)."""
    hour: np.ndarray
    it_load: np.ndarray
    fac_load: np.ndarray
    renewable: np.ndarray
    price: np.ndarray
    sell_price: np.ndarray
    carbon: np.ndarray
    # baseline 参考
    baseline_soc: np.ndarray
    baseline_rc: np.ndarray
    baseline_gc: np.ndarray
    baseline_dp: np.ndarray
    baseline_gp: np.ndarray
    baseline_gs: np.ndarray
    baseline_used: np.ndarray
    baseline_curt: np.ndarray
    baseline_carbon: np.ndarray
    baseline_cost: np.ndarray


@dataclass
class Q3Data:
    pue: np.ndarray
    storage: StorageParams
    regions: Dict[str, RegionSeries]
    raw: pd.DataFrame


def load_q3_data() -> Q3Data:
    gpu = pd.read_excel(DATA_DIR / "GPU_information.xlsx", sheet_name="GPU中心基础情况")
    gpu = gpu.set_index("Region").reindex(REGIONS)
    pue = gpu["PUE"].to_numpy(float)

    st = pd.read_excel(DATA_DIR / "storage_information.xlsx", sheet_name="storage_information")
    st = st.set_index("Region").reindex(REGIONS)
    storage = StorageParams(
        capacity=st["StorageCapacity_MWh"].to_numpy(float),
        soc_min=st["MinSOC_MWh"].to_numpy(float),
        soc_init=st["InitialSOC_MWh"].to_numpy(float),
        max_charge=st["MaxChargePower_MW"].to_numpy(float),
        max_discharge=st["MaxDischargePower_MW"].to_numpy(float),
        eta_charge=st["ChargeEfficiency"].to_numpy(float),
        eta_discharge=st["DischargeEfficiency"].to_numpy(float),
        sell_limit=st["SellLimit_MW"].to_numpy(float),
        max_import=st["MaxGridImport_MW"].to_numpy(float),
    )

    rt = pd.read_excel(DATA_DIR / "region_time_data.xlsx", sheet_name="region_time_data")
    rt = rt[(rt["Hour"] >= 0) & (rt["Hour"] < N_HOURS)].copy()
    rt["ri"] = rt["Region"].map(REGION_IDX)
    rt = rt.sort_values(["Region", "Hour"])

    regions: Dict[str, RegionSeries] = {}
    for r in REGIONS:
        sub = rt[rt["Region"] == r].sort_values("Hour")
        ai = sub["Baseline_AI_IT_Load_MW"].to_numpy(float)
        nonai = sub["NonAI_IT_Load_MW"].to_numpy(float)
        it = ai + nonai
        ri = REGION_IDX[r]
        fac = it * pue[ri]
        regions[r] = RegionSeries(
            hour=sub["Hour"].to_numpy(int),
            it_load=it,
            fac_load=fac,
            renewable=sub["AvailableRenewable_MW"].to_numpy(float),
            price=sub["ElectricityPrice_CNY_per_MWh"].to_numpy(float),
            sell_price=sub["SellPrice_CNY_per_MWh"].to_numpy(float),
            carbon=sub["CarbonIntensity_tCO2_per_MWh"].to_numpy(float),
            baseline_soc=sub["SOC_MWh"].to_numpy(float),
            baseline_rc=sub["RenewableCharge_MW"].to_numpy(float),
            baseline_gc=sub["GridCharge_MW"].to_numpy(float),
            baseline_dp=sub["DischargePower_MW"].to_numpy(float),
            baseline_gp=sub["GridPurchase_MW"].to_numpy(float),
            baseline_gs=sub["GridSell_MW"].to_numpy(float),
            baseline_used=sub["UsedRenewable_MW"].to_numpy(float),
            baseline_curt=sub["Curtailment_MW"].to_numpy(float),
            baseline_carbon=sub["CarbonEmission_tCO2"].to_numpy(float),
            baseline_cost=sub["GridPurchase_MW"].to_numpy(float) * sub["ElectricityPrice_CNY_per_MWh"].to_numpy(float)
            - sub["GridSell_MW"].to_numpy(float) * sub["SellPrice_CNY_per_MWh"].to_numpy(float),
        )

    print(f"[data] regions={len(REGIONS)}  hours={N_HOURS}  tasks=固定Baseline IT负荷")
    return Q3Data(pue=pue, storage=storage, regions=regions, raw=rt)
