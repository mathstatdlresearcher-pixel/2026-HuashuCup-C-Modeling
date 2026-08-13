# -*- coding: utf-8 -*-
"""资源状态、重叠计算、可行性检验."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from config import N_HOURS, REGIONS, TASK_DEADLINE
from data import Infra, PowerCube
from energy import settle_delta, settle_hour


def overlap(s: float, d_h: float, t: int) -> float:
    return max(0.0, min(s + d_h, t + 1) - max(s, float(t)))


def overlap_slices(s: float, d_h: float) -> List[Tuple[int, float]]:
    if d_h <= 0:
        return []
    end = s + d_h
    h0 = max(0, int(np.floor(s)))
    last_h = int(np.floor(TASK_DEADLINE - 1e-9))
    h1 = min(last_h, int(np.floor(end - 1e-9)))
    out = []
    for t in range(h0, h1 + 1):
        o = overlap(s, d_h, t)
        if o > 1e-12:
            out.append((t, o))
    return out


def finishes_by_deadline(start: float, d_h: float, deadline: float) -> bool:
    return float(start) + float(d_h) <= float(deadline) + 1e-9


class ResourceState:
    def __init__(self, infra: Infra, cube: PowerCube):
        self.infra = infra
        self.cube = cube
        self.gpu = np.zeros((N_HOURS, 6), float)
        self.ai_it = np.zeros((N_HOURS, 6), float)

    def clone_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.gpu.copy(), self.ai_it.copy()

    def restore_arrays(self, gpu: np.ndarray, ai_it: np.ndarray) -> None:
        self.gpu[:] = gpu
        self.ai_it[:] = ai_it

    def can_place(self, ri: int, s: float, d_h: float, g: int, p: float) -> bool:
        if not finishes_by_deadline(s, d_h, TASK_DEADLINE):
            return False
        cap = self.infra.gpu[ri]
        max_it = self.infra.max_it[ri]
        max_fac = self.infra.max_fac[ri]
        pue = self.infra.pue[ri]
        mgi = self.infra.max_grid_import[ri]
        sell_lim = self.infra.sell_limit[ri]
        for t, o in overlap_slices(s, d_h):
            if t >= TASK_DEADLINE:
                return False
            if self.gpu[t, ri] + g * o > cap + 1e-6:
                return False
            ai = self.ai_it[t, ri] + g * p * o
            it = self.cube.nonai[t, ri] + ai
            if it > max_it + 1e-6 or it * pue > max_fac + 1e-6:
                return False
            st = settle_hour(
                it * pue,
                self.cube.renewable[t, ri],
                self.cube.price[t, ri],
                self.cube.sell_price[t, ri],
                self.cube.carbon[t, ri],
                sell_lim,
                mgi,
            )
            if st["grid_import_violation"] > 1e-6:
                return False
        return True

    def place(self, ri: int, s: float, d_h: float, g: int, p: float) -> None:
        for t, o in overlap_slices(s, d_h):
            self.gpu[t, ri] += g * o
            self.ai_it[t, ri] += g * p * o

    def remove(self, ri: int, s: float, d_h: float, g: int, p: float) -> None:
        for t, o in overlap_slices(s, d_h):
            self.gpu[t, ri] -= g * o
            self.ai_it[t, ri] -= g * p * o

    def marginal_objectives(
        self, ri: int, s: float, d_h: float, g: int, p: float
    ) -> Tuple[float, float, float, float]:
        pue = self.infra.pue[ri]
        sell_lim = self.infra.sell_limit[ri]
        mgi = self.infra.max_grid_import[ri]
        d_cost = d_carb = d_curt = d_eta = 0.0
        for t, o in overlap_slices(s, d_h):
            ai_add = g * p * o
            old_tl = (self.cube.nonai[t, ri] + self.ai_it[t, ri]) * pue
            new_tl = old_tl + ai_add * pue
            dc, de, dq, deta = settle_delta(
                old_tl,
                new_tl,
                self.cube.renewable[t, ri],
                self.cube.price[t, ri],
                self.cube.sell_price[t, ri],
                self.cube.carbon[t, ri],
                sell_lim,
                mgi,
            )
            d_cost += dc
            d_carb += de
            d_curt += dq
            d_eta += deta
        return d_cost, d_carb, d_curt, d_eta

    def avg_cpi_during(self, ri: int, s: float, d_h: float) -> float:
        vals = []
        for t, o in overlap_slices(s, d_h):
            if o > 0:
                vals.append(float(self.cube.cpi[t, ri]))
        return float(np.mean(vals)) if vals else 0.0


def feasible_regions(src_i: int, max_lat: int, lat: np.ndarray) -> List[int]:
    return [ri for ri in range(6) if int(lat[src_i, ri]) <= max_lat]


def feasible_starts(
    arrive: float,
    d_h: float,
    latest_finish: float,
    realtime: bool,
    max_wait: float,
    stride: int,
) -> List[float]:
    deadline = min(float(latest_finish), float(TASK_DEADLINE))
    if realtime:
        return [arrive] if finishes_by_deadline(arrive, d_h, deadline) else []
    latest_start = deadline - d_h
    if latest_start < arrive - 1e-9:
        return []
    hi = min(latest_start, arrive + max_wait)
    lo = int(np.ceil(arrive - 1e-9))
    hi_i = int(np.floor(hi + 1e-9))
    if hi_i < lo:
        return [arrive] if arrive <= latest_start + 1e-9 else []
    starts = []
    for s in range(lo, hi_i + 1, max(1, stride)):
        st = float(max(s, arrive))
        if st <= latest_start + 1e-9:
            starts.append(st)
    if arrive <= latest_start + 1e-9 and (not starts or abs(starts[0] - arrive) > 1e-9):
        starts.insert(0, arrive)
    out, seen = [], set()
    for st in starts:
        key = round(st, 6)
        if key not in seen:
            seen.add(key)
            out.append(st)
    return out
