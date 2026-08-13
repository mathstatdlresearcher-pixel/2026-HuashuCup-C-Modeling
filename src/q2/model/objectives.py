# -*- coding: utf-8 -*-
"""多目标决策：加权归一化 + TOPSIS 贴近度."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Weights:
    cost: float = 0.32
    carbon: float = 0.32
    renewable: float = 0.18
    curtail: float = 0.08
    latency: float = 0.06
    migration: float = 0.14
    wait: float = 0.04


def _minmax(arr: np.ndarray, higher_better: bool = False) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    norm = (arr - lo) / (hi - lo)
    return 1.0 - norm if higher_better else norm


def topsis_score(
    costs: np.ndarray,
    carbons: np.ndarray,
    curts: np.ndarray,
    etas: np.ndarray,
    lat_norms: np.ndarray,
    waits: np.ndarray,
    migs: np.ndarray,
    w: Weights,
) -> np.ndarray:
    """TOPSIS 贴近度（越大越好）→ 返回负值供 argmin 使用."""
    mat = np.column_stack(
        [
            _minmax(costs),
            _minmax(carbons),
            _minmax(curts),
            _minmax(-etas),  # eta 越大越好
            _minmax(lat_norms),
            _minmax(waits),
            _minmax(migs),
        ]
    )
    weights = np.array(
        [w.cost, w.carbon, w.curtail, w.renewable, w.latency, w.wait, w.migration],
        float,
    )
    weights /= weights.sum()
    weighted = mat * weights
    ideal = weighted.min(axis=0)
    nadir = weighted.max(axis=0)
    d_pos = np.linalg.norm(weighted - ideal, axis=1)
    d_neg = np.linalg.norm(weighted - nadir, axis=1)
    closeness = d_neg / (d_pos + d_neg + 1e-12)
    return -closeness  # negate for min-selection


def composite_score(
    cands: Sequence[Tuple],
    w: Weights,
    task_type: str,
    use_topsis: bool = True,
) -> np.ndarray:
    """
    cands tuple:
      (d_cost, d_carb, d_curt, d_eta, lat_norm, wait, mig, latency, ri, st, cpi_avg)
    """
    if not cands:
        return np.array([])
    costs = np.array([c[0] for c in cands], float)
    carbs = np.array([c[1] for c in cands], float)
    curts = np.array([c[2] for c in cands], float)
    etas = np.array([c[3] for c in cands], float)
    lat_n = np.array([c[4] for c in cands], float)
    waits = np.array([c[5] for c in cands], float)
    migs = np.array([c[6] for c in cands], float)
    cpis = np.array([c[10] if len(c) > 10 else 0.0 for c in cands], float)

    if use_topsis and len(cands) >= 3:
        base = topsis_score(costs, carbs, curts, etas, lat_n, waits, migs, w)
    else:
        c_bar = _minmax(costs)
        e_bar = _minmax(carbs)
        q_bar = _minmax(curts)
        r_bar = _minmax(-etas)
        base = w.cost * c_bar + w.carbon * e_bar + w.curtail * q_bar + w.renewable * r_bar

    mig_w = w.migration + (0.08 if task_type == "AITraining" else 0.22)
    scores = base.copy()
    for i, c in enumerate(cands):
        scores[i] += mig_w * c[6]
        scores[i] += w.latency * c[4]
        scores[i] += w.wait * min(c[5], 12.0) / 12.0
        scores[i] += 0.03 * cpis[i]
    return scores


def pick_best(
    cands: List[Tuple],
    w: Weights,
    task_type: str,
    mig_min_gain: float,
    mode: str,
) -> Optional[Tuple]:
    if not cands:
        return None
    if mode == "baseline":
        return min(cands, key=lambda x: (x[5], x[6], x[7], x[0], x[1]))

    if task_type == "RealTimeInference":
        return min(cands, key=lambda x: (x[5], x[6], x[7], x[0], x[1]))

    use_topsis = mode == "carbon" and len(cands) >= 4
    scores = composite_score(cands, w, task_type, use_topsis=use_topsis)
    best_i = int(np.argmin(scores))
    best_j = scores[best_i]

    for i, j in enumerate(scores):
        if abs(j - best_j) <= 1e-12:
            cur, prev = cands[i], cands[best_i]
            if (cur[6], cur[7], cur[5], cur[9]) < (prev[6], prev[7], prev[5], prev[9]):
                best_i = i

    local_idx = [i for i, c in enumerate(cands) if c[6] == 0]
    if local_idx and cands[best_i][6] == 1:
        i_loc = min(local_idx, key=lambda i: (scores[i], cands[i][7], cands[i][5]))
        if scores[best_i] > scores[i_loc] - mig_min_gain + 1e-12:
            best_i = i_loc
    return cands[best_i]
