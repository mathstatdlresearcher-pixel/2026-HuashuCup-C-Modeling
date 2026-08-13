# -*- coding: utf-8 -*-
"""数据加载 + 衍生特征（碳-价联合指数）."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from config import DATA_DIR, N_HOURS, REGION_IDX, REGIONS, SETTLEMENT, TASK_TYPES
from energy import carbon_price_index


@dataclass
class Infra:
    gpu: np.ndarray
    max_it: np.ndarray
    max_fac: np.ndarray
    pue: np.ndarray
    sell_limit: np.ndarray
    max_grid_import: np.ndarray
    power: Dict[str, float]


@dataclass
class PowerCube:
    price: np.ndarray
    sell_price: np.ndarray
    carbon: np.ndarray
    renewable: np.ndarray
    nonai: np.ndarray
    period: np.ndarray
    cpi: np.ndarray  # carbon-price index per (hour, region)


def load_infra() -> Infra:
    gpu = pd.read_excel(DATA_DIR / "GPU_information.xlsx", sheet_name="GPU中心基础情况")
    gpu = gpu.set_index("Region").reindex(REGIONS)
    power_df = pd.read_excel(DATA_DIR / "power_mapping.xlsx", sheet_name="任务功率映射")
    power = dict(zip(power_df["TaskType"], power_df["GPU_Power_MW_per_EquivalentGPU"]))
    st = pd.read_excel(DATA_DIR / "storage_information.xlsx", sheet_name="storage_information")
    st = st.set_index("Region").reindex(REGIONS)
    return Infra(
        gpu=gpu["Available_GPU"].to_numpy(float),
        max_it=gpu["Max_IT_Power_MW"].to_numpy(float),
        max_fac=gpu["Max_Facility_Power_MW"].to_numpy(float),
        pue=gpu["PUE"].to_numpy(float),
        sell_limit=st["SellLimit_MW"].to_numpy(float),
        max_grid_import=st["MaxGridImport_MW"].to_numpy(float),
        power=power,
    )


def load_latency() -> np.ndarray:
    lat = pd.read_excel(DATA_DIR / "network_latency.xlsx", sheet_name="network_latency")
    mat = lat.pivot(index="FromRegion", columns="ToRegion", values="NetworkLatency_ms")
    return mat.reindex(index=REGIONS, columns=REGIONS).to_numpy(dtype=np.int32)


def load_power_cube() -> PowerCube:
    rt = pd.read_excel(DATA_DIR / "region_time_data.xlsx", sheet_name="region_time_data")
    rt = rt[(rt["Hour"] >= 0) & (rt["Hour"] < N_HOURS)].copy()
    rt["ri"] = rt["Region"].map(REGION_IDX)

    def _pivot(col, fill=0.0, dtype=float):
        arr = np.full((N_HOURS, 6), fill, dtype=object if dtype is object else dtype)
        p = rt.pivot_table(index="Hour", columns="ri", values=col, aggfunc="first")
        for h, row in p.iterrows():
            h = int(h)
            for ri, val in row.items():
                if pd.notna(val):
                    arr[h, int(ri)] = val
        return arr

    price = _pivot("ElectricityPrice_CNY_per_MWh").astype(float)
    carbon = _pivot("CarbonIntensity_tCO2_per_MWh").astype(float)
    renewable = _pivot("AvailableRenewable_MW").astype(float)
    cpi = np.zeros_like(price)
    for t in range(N_HOURS):
        for ri in range(6):
            cpi[t, ri] = carbon_price_index(price[t, ri], carbon[t, ri], renewable[t, ri])

    return PowerCube(
        price=price,
        sell_price=_pivot("SellPrice_CNY_per_MWh").astype(float),
        carbon=carbon,
        renewable=renewable,
        nonai=_pivot("NonAI_IT_Load_MW").astype(float),
        period=_pivot("PricePeriod", fill="Flat", dtype=object),
        cpi=cpi,
    )


def load_tasks() -> pd.DataFrame:
    w = pd.read_excel(DATA_DIR / "workload_trace.xlsx", sheet_name="Sheet1")
    w = w.copy()
    w["TaskType"] = pd.Categorical(w["TaskType"], categories=TASK_TYPES, ordered=True)
    w["SourceRegion"] = pd.Categorical(w["SourceRegion"], categories=REGIONS, ordered=True)
    w["Duration_min"] = w["EstimatedDuration_min"].astype(int)
    w["Arrive"] = w["ArrivalHour"].astype(float)
    w = w[w["ArrivalHour"].astype(int) <= 2399].copy()
    w["LatestFinish"] = w["LatestFinishHour"].astype(int).clip(upper=SETTLEMENT)
    return w.sort_values(["ArrivalHour", "TaskID"]).reset_index(drop=True)


def load_all():
    print("[data] loading datasets ...")
    infra = load_infra()
    lat = load_latency()
    cube = load_power_cube()
    tasks = load_tasks()
    print(f"[data] tasks={len(tasks):,}  hours={N_HOURS}  regions={len(REGIONS)}")
    return {"infra": infra, "lat": lat, "cube": cube, "tasks": tasks}
