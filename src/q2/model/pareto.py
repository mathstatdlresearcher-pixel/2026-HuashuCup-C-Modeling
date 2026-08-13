# -*- coding: utf-8 -*-
"""Pareto 权重扫描与非支配解提取."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import PARETO_WEIGHT_GRID
from data import Infra, PowerCube
from model.objectives import Weights
from model.scheduler import schedule


def run_pareto_sweep(
    tasks: pd.DataFrame,
    infra: Infra,
    lat: np.ndarray,
    cube: PowerCube,
    grid: List[Tuple[float, float, float]] = None,
) -> pd.DataFrame:
    """扫描 (w_cost, w_carbon, w_renewable) 组合，返回各方案指标."""
    grid = grid or PARETO_WEIGHT_GRID
    rows = []
    for i, (wc, we, wr) in enumerate(grid):
        w = Weights(cost=wc, carbon=we, renewable=wr, curtail=0.08, latency=0.06, migration=0.12, wait=0.04)
        print(f"[pareto] sweep {i+1}/{len(grid)}  w=({wc},{we},{wr})")
        _, pack = schedule(tasks, infra, lat, cube, mode="carbon", weights=w, progress_every=20000)
        m = pack["metrics"]
        rows.append(
            {
                "id": i,
                "w_cost": wc,
                "w_carbon": we,
                "w_renewable": wr,
                "F1_cost_CNY": m["F1_cost_CNY"],
                "F2_carbon_tCO2": m["F2_carbon_tCO2"],
                "renewable_utilization": m["renewable_utilization"],
                "AI_attr_cost_CNY": m["AI_attr_cost_CNY"],
                "AI_attr_carbon_tCO2": m["AI_attr_carbon_tCO2"],
                "migration_rate": m["migration_rate"],
                "mean_latency_ms": m["mean_latency_ms"],
                "n_migrations": m["n_migrations"],
                "elapsed_sec": m["elapsed_sec"],
            }
        )
    return pd.DataFrame(rows)


def extract_pareto_front(df: pd.DataFrame, minimize_cols: List[str]) -> pd.DataFrame:
    """非支配解：在 minimize_cols 上均不被其他解支配."""
    vals = df[minimize_cols].to_numpy(float)
    n = len(df)
    dominated = np.zeros(n, bool)
    for i in range(n):
        if dominated[i]:
            continue
        for j in range(n):
            if i == j or dominated[j]:
                continue
            if np.all(vals[j] <= vals[i]) and np.any(vals[j] < vals[i]):
                dominated[i] = True
                break
    return df.loc[~dominated].copy().reset_index(drop=True)
