# -*- coding: utf-8 -*-
"""问题4 · 场景扰动：碳约束 / 电价机制 / 新能源波动."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import N_HOURS, REGIONS
from core.joint_data import PowerCube


@dataclass
class ScenarioSpec:
    carbon_name: str = "Medium"
    pricing_name: str = "TOU_Original"
    re_name: str = "Baseline"
    cap_factor: Optional[float] = 0.85
    storage_w_carbon: float = 0.35

    @property
    def tag(self) -> str:
        return f"{self.carbon_name}|{self.pricing_name}|{self.re_name}"


def _carbon_linked_price(price: np.ndarray, carbon: np.ndarray, beta: float = 0.35) -> np.ndarray:
    cref = max(float(np.median(carbon[carbon > 0])), 1e-6)
    return price * (1.0 + beta * carbon / cref)


def _flat_price(price: np.ndarray) -> np.ndarray:
    out = price.copy()
    for ri in range(price.shape[1]):
        mu = float(np.mean(price[:, ri]))
        out[:, ri] = mu
    return out


def apply_re_scenario(
    renewable: np.ndarray,
    re_name: str,
    scale: float,
    volatility: float,
    seed: int = 42,
) -> np.ndarray:
    re = renewable.copy() * scale
    if volatility <= 0:
        return np.maximum(re, 0.0)
    rng = np.random.default_rng(seed + hash(re_name) % 997)
    T = re.shape[0]
    seasonal = 1.0 + volatility * np.sin(2 * np.pi * np.arange(T) / 24.0)
    noise = 1.0 + volatility * 0.5 * rng.standard_normal(re.shape)
    re = re * seasonal[:, None] * noise
    return np.maximum(re, 0.0)


def build_scenario_cube(
    base: PowerCube,
    spec: ScenarioSpec,
    re_cfg: dict,
    pricing_mode: str,
) -> PowerCube:
    cube = copy.deepcopy(base)
    cube.renewable = apply_re_scenario(
        base.renewable,
        spec.re_name,
        re_cfg["scale"],
        re_cfg["volatility"],
    )
    if pricing_mode == "flat":
        cube.price = _flat_price(base.price)
    elif pricing_mode == "carbon_linked":
        cube.price = _carbon_linked_price(base.price, base.carbon)
    # 更新 CPI
    from core.bridge import import_q2
    carbon_price_index = import_q2("energy").carbon_price_index

    for t in range(N_HOURS):
        for ri in range(len(REGIONS)):
            cube.cpi[t, ri] = carbon_price_index(
                cube.price[t, ri], cube.carbon[t, ri], cube.renewable[t, ri]
            )
    return cube


def carbon_cap_tco2(baseline_total: float, cap_factor: Optional[float]) -> Optional[float]:
    if cap_factor is None:
        return None
    return baseline_total * cap_factor
