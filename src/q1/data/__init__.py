# -*- coding: utf-8 -*-
"""Data loading and feature engineering utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import DATA_DIR, REGIONS, TASK_TYPES


def load_all(data_dir: Path | None = None) -> Dict[str, pd.DataFrame]:
    data_dir = Path(data_dir or DATA_DIR)
    gpu = pd.read_excel(data_dir / "GPU_information.xlsx", sheet_name="GPU中心基础情况")
    workload = pd.read_excel(data_dir / "workload_trace.xlsx", sheet_name="Sheet1")
    latency = pd.read_excel(data_dir / "network_latency.xlsx", sheet_name="network_latency")
    region_time = pd.read_excel(data_dir / "region_time_data.xlsx", sheet_name="region_time_data")
    power = pd.read_excel(data_dir / "power_mapping.xlsx", sheet_name="任务功率映射")
    storage = None
    storage_path = data_dir / "storage_information.xlsx"
    if storage_path.exists():
        storage = pd.read_excel(storage_path, sheet_name="storage_information")

    workload = workload.copy()
    workload["Duration_h"] = np.ceil(workload["EstimatedDuration_min"] / 60.0).astype(int)
    workload["Duration_h"] = workload["Duration_h"].clip(lower=1)
    workload["GPU_Hours"] = workload["GPU_Demand"] * workload["Duration_h"]
    workload["TaskType"] = pd.Categorical(workload["TaskType"], categories=TASK_TYPES, ordered=True)
    workload["SourceRegion"] = pd.Categorical(workload["SourceRegion"], categories=REGIONS, ordered=True)

    power_map = dict(zip(power["TaskType"], power["GPU_Power_MW_per_EquivalentGPU"]))
    gpu = gpu.set_index("Region").reindex(REGIONS).reset_index()

    return {
        "gpu": gpu,
        "workload": workload,
        "latency": latency,
        "region_time": region_time,
        "power": power,
        "power_map": power_map,
        "storage": storage,
    }


def build_hourly_demand(workload: pd.DataFrame) -> pd.DataFrame:
    """Hourly arrived GPU demand by region and task type (arrival-hour aggregation)."""
    g = (
        workload.groupby(["ArrivalHour", "SourceRegion", "TaskType"], observed=False)
        .agg(
            TaskCount=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            Duration_Mean=("Duration_h", "mean"),
        )
        .reset_index()
    )
    hours = np.arange(0, 2400)
    idx = pd.MultiIndex.from_product(
        [hours, REGIONS, TASK_TYPES], names=["ArrivalHour", "SourceRegion", "TaskType"]
    )
    full = g.set_index(["ArrivalHour", "SourceRegion", "TaskType"]).reindex(idx, fill_value=0).reset_index()
    full["GPU_Demand_Mean"] = full["GPU_Demand_Mean"].fillna(0)
    full["Duration_Mean"] = full["Duration_Mean"].fillna(0)
    return full


def build_total_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    total = (
        hourly.groupby("ArrivalHour", as_index=False)
        .agg(
            TaskCount=("TaskCount", "sum"),
            GPU_Demand_Sum=("GPU_Demand_Sum", "sum"),
            GPU_Hours_Sum=("GPU_Hours_Sum", "sum"),
        )
        .sort_values("ArrivalHour")
    )
    return total


def latency_matrix(latency: pd.DataFrame) -> pd.DataFrame:
    mat = latency.pivot(index="FromRegion", columns="ToRegion", values="NetworkLatency_ms")
    return mat.reindex(index=REGIONS, columns=REGIONS)


def summarize_stats(workload: pd.DataFrame, hourly: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    by_region = (
        workload.groupby("SourceRegion", observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            GPU_Demand_Std=("GPU_Demand", "std"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
            Duration_Mean_min=("EstimatedDuration_min", "mean"),
        )
        .reindex(REGIONS)
    )
    by_type = (
        workload.groupby("TaskType", observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            GPU_Demand_Std=("GPU_Demand", "std"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
            Duration_Mean_min=("EstimatedDuration_min", "mean"),
            MaxLatency_Mean=("MaxLatency_ms", "mean"),
        )
        .reindex(TASK_TYPES)
    )
    by_region_type = (
        workload.groupby(["SourceRegion", "TaskType"], observed=False)
        .agg(
            Tasks=("TaskID", "count"),
            GPU_Demand_Sum=("GPU_Demand", "sum"),
            GPU_Demand_Mean=("GPU_Demand", "mean"),
            GPU_Hours_Sum=("GPU_Hours", "sum"),
        )
        .reset_index()
    )
    pivot_gpu = by_region_type.pivot(index="SourceRegion", columns="TaskType", values="GPU_Demand_Sum").reindex(
        index=REGIONS, columns=TASK_TYPES
    )
    hourly_region = (
        hourly.groupby(["ArrivalHour", "SourceRegion"], observed=False)["GPU_Demand_Sum"].sum().reset_index()
    )
    return {
        "by_region": by_region,
        "by_type": by_type,
        "by_region_type": by_region_type,
        "pivot_gpu": pivot_gpu,
        "hourly_region": hourly_region,
    }
