# -*- coding: utf-8 -*-
"""
问题4 · MOEA/D 多目标分解进化算法

参考 Zhang & Li (2007)，在 PolicyVector 空间搜索 Pareto 近似解。
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from config import MOEAD_GEN, MOEAD_NEIGHBOR, MOEAD_POP
from core.joint_evaluator import EvalResult, evaluate_policy
from core.scheduler_bridge import PolicyVector


def _uniform_weights(n_obj: int, n_pop: int, seed: int = 0) -> np.ndarray:
    """Das-Dennis 风格简化：随机 Dirichlet 权重."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(n_obj), size=n_pop)
    return w


def _tchebycheff(f: np.ndarray, weight: np.ndarray, z: np.ndarray) -> float:
    w = np.maximum(weight, 1e-6)
    w = w / w.sum()
    return float(np.max(w * np.abs(f - z)))


def _neighbors(i: int, n_pop: int, T: int) -> List[int]:
    left = max(0, i - T // 2)
    right = min(n_pop, left + T)
    left = max(0, right - T)
    return list(range(left, right))


def run_moead(
    evaluate_fn: Callable[[PolicyVector], Tuple[np.ndarray, EvalResult]],
    n_obj: int = 6,
    n_pop: int = MOEAD_POP,
    n_gen: int = MOEAD_GEN,
    T: int = MOEAD_NEIGHBOR * 2 + 1,
    seed: int = 2026,
) -> Tuple[List[PolicyVector], np.ndarray, List[EvalResult]]:
    rng = np.random.default_rng(seed)
    weights = _uniform_weights(n_obj, n_pop, seed)
    population = [PolicyVector.from_array(rng.random(8)) for _ in range(n_pop)]
    F = np.zeros((n_pop, n_obj))
    archive: List[EvalResult] = []

    for i, pol in enumerate(population):
        f, res = evaluate_fn(pol)
        F[i] = f
        archive.append(res)

    z = F.min(axis=0)

    for gen in range(n_gen):
        for i in range(n_pop):
            nb = _neighbors(i, n_pop, T)
            j = int(rng.choice(nb))
            parent = population[j]
            child_x = parent.to_array() + rng.normal(0, 0.08, 8)
            child_x = np.clip(child_x, 0, 1)
            child = PolicyVector.from_array(child_x)
            f_child, res_child = evaluate_fn(child)

            for k in nb:
                if _tchebycheff(f_child, weights[k], z) <= _tchebycheff(F[k], weights[k], z):
                    population[k] = child
                    F[k] = f_child
                    archive[k] = res_child
            z = np.minimum(z, f_child)
        print(f"  [MOEA/D] gen={gen+1}/{n_gen}  ideal={z.round(4)}")

    # 非支配排序取第一前沿
    nd_idx = _nondominated(F)
    return [population[i] for i in nd_idx], F[nd_idx], [archive[i] for i in nd_idx]


def _nondominated(F: np.ndarray) -> List[int]:
    n = len(F)
    keep = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if np.all(F[j] <= F[i] + 1e-9) and np.any(F[j] < F[i] - 1e-9):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def pick_compromise(F: np.ndarray, policies: List[PolicyVector], archive: List[EvalResult]) -> Tuple[PolicyVector, EvalResult]:
    """距理想点最近；优先选有任务迁移的解（问题4核心机制）."""
    fmin, fmax = F.min(0), F.max(0)
    span = np.maximum(fmax - fmin, 1e-9)
    Fn = (F - fmin) / span
    dist = np.linalg.norm(Fn, axis=1)

    mig_idx = [i for i, r in enumerate(archive) if r.metrics.n_migrations > 0]
    if mig_idx:
        # 在有迁移的解中取距理想点最近者
        i = int(mig_idx[int(np.argmin(dist[mig_idx]))])
    else:
        i = int(np.argmin(dist))
    return policies[i], archive[i]
