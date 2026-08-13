# -*- coding: utf-8 -*-
"""问题4 · Q2 调度桥接（启用跨区任务迁移）."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from core.bridge import import_q2

_obj = import_q2("objectives")
_sched = import_q2("scheduler")
_data = import_q2("data")

Infra = _data.Infra
PowerCube = _data.PowerCube
Weights = _obj.Weights
schedule = _sched.schedule

# Q4 协同优化：开放批量/训练迁移，提高迁移配额
Q4_ALLOW_MIG_BATCH = True
Q4_ALLOW_MIG_TRAIN = True
Q4_MAX_MIGRATIONS = 150


def _apply_q4_migration_flags() -> None:
    """Patch Q2 调度器常量（模块 import 时已绑定，需写回 scheduler 命名空间）."""
    _sched.ALLOW_MIG_BATCH = Q4_ALLOW_MIG_BATCH
    _sched.ALLOW_MIG_TRAIN = Q4_ALLOW_MIG_TRAIN
    _sched.MAX_MIGRATION_COUNT = Q4_MAX_MIGRATIONS


@dataclass
class PolicyVector:
    w_cost: float = 0.28
    w_carbon: float = 0.28
    w_renewable: float = 0.20
    w_latency: float = 0.08
    w_migration: float = 0.06
    w_curtail: float = 0.08
    gc_keep: float = 0.68
    peak_discharge: float = 0.14
    mig_min_gain: float = 0.012

    def to_weights(self) -> Weights:
        return Weights(
            cost=self.w_cost,
            carbon=self.w_carbon,
            renewable=self.w_renewable,
            latency=self.w_latency,
            curtail=self.w_curtail,
            migration=self.w_migration,
            wait=0.04,
        )

    @classmethod
    def from_array(cls, x: np.ndarray) -> "PolicyVector":
        x = np.clip(x, 0, 1)
        wc = x[:4].copy()
        s = wc.sum()
        if s < 1e-9:
            wc = np.array([0.20, 0.35, 0.25, 0.08])
        else:
            wc /= s
        return cls(
            w_cost=float(wc[0]),
            w_carbon=float(wc[1]),
            w_renewable=float(wc[2]),
            w_latency=float(wc[3]),
            w_migration=float(0.04 + 0.20 * x[4]),
            gc_keep=float(0.50 + 0.40 * x[5]),
            peak_discharge=float(0.05 + 0.25 * x[6]),
            mig_min_gain=float(0.004 + 0.016 * x[7]) if len(x) > 7 else 0.010,
        )

    def to_array(self) -> np.ndarray:
        return np.array([
            self.w_cost, self.w_carbon, self.w_renewable, self.w_latency,
            (self.w_migration - 0.04) / 0.20,
            (self.gc_keep - 0.50) / 0.40,
            (self.peak_discharge - 0.05) / 0.25,
            (self.mig_min_gain - 0.004) / 0.016,
        ], float)


def run_compute_schedule(
    tasks: pd.DataFrame,
    infra: Infra,
    lat: np.ndarray,
    cube: PowerCube,
    policy: PolicyVector,
    mode: str = "carbon",
    progress_every: int = 0,
) -> Tuple[pd.DataFrame, Dict]:
    _apply_q4_migration_flags()
    sched, pack = schedule(
        tasks, infra, lat, cube,
        mode=mode,
        weights=policy.to_weights(),
        mig_min_gain=policy.mig_min_gain,
        max_migrations=Q4_MAX_MIGRATIONS,
        progress_every=progress_every,
    )
    return sched, pack["metrics"]
