# -*- coding: utf-8 -*-
"""问题2 · 精英版碳感知调度 — 全局配置."""
from pathlib import Path

Q_DIR = Path(__file__).resolve().parent
SRC_ROOT = Q_DIR.parent
PROJ_ROOT = SRC_ROOT.parent
DATA_DIR = PROJ_ROOT / "data"
OUT_ROOT = PROJ_ROOT / "outputs" / "q2"
PKG_ROOT = OUT_ROOT
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"
DOC_DIR = PROJ_ROOT / "docs"
INTERACTIVE_DIR = OUT_ROOT / "interactive"

for d in (RES_DIR, FIG_DIR, INTERACTIVE_DIR, DOC_DIR):
    d.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_IDX = {r: i for i, r in enumerate(REGIONS)}
TASK_TYPES = ["RealTimeInference", "BatchInference", "AITraining"]

MAIN_END = 2399
CLOSURE_START = 2400
CLOSURE_END = 2404
TASK_DEADLINE = 2405.0
SETTLEMENT = 2406
N_HOURS = SETTLEMENT + 1

COST_SCALE = 1e8

# ── 多目标权重（CarbonAware 默认） ──
W_COST = 0.32
W_CARBON = 0.32
W_RENEWABLE = 0.18
W_CURTAIL = 0.08
W_LATENCY = 0.06
W_MIGRATION = 0.14
W_WAIT = 0.04

MIG_MIN_GAIN = 0.045
MAX_WAIT_BATCH = 8.0
MAX_WAIT_TRAIN = 14.0
START_STRIDE_BATCH = 1
START_STRIDE_TRAIN = 2

ALLOW_MIG_BATCH = False
ALLOW_MIG_TRAIN = True
MAX_MIGRATION_COUNT = 500

# Pareto 权重扫描（--fast 时跳过）
PARETO_WEIGHT_GRID = [
    (0.50, 0.40, 0.10),
    (0.40, 0.50, 0.10),
    (0.35, 0.35, 0.30),
    (0.30, 0.30, 0.40),
    (0.25, 0.25, 0.50),
]

# 可视化
FIG_DPI = 360

THEME = {
    "bg": "#FFFFFF",
    "panel": "#FAFBFC",
    "card": "#FFFFFF",
    "grid": "#E2E8F0",
    "text": "#1E293B",
    "muted": "#64748B",
    "cyan": "#0891B2",
    "teal": "#0D9488",
    "rose": "#E11D48",
    "amber": "#D97706",
    "violet": "#7C3AED",
    "blue": "#2563EB",
    "lime": "#65A30D",
}

REGION_COLORS = {
    "RegionA": "#2563EB",
    "RegionB": "#0891B2",
    "RegionC": "#059669",
    "RegionD": "#D97706",
    "RegionE": "#DC2626",
    "RegionF": "#7C3AED",
}

TASK_COLORS = {
    "RealTimeInference": "#DC2626",
    "BatchInference": "#2563EB",
    "AITraining": "#D97706",
}

REGION_CN = {
    "RegionA": "东部高负荷A",
    "RegionB": "东部综合B",
    "RegionC": "东部边缘C",
    "RegionD": "西部算力D",
    "RegionE": "光伏富集E",
    "RegionF": "风电富集F",
}

TASK_CN = {
    "RealTimeInference": "实时推理",
    "BatchInference": "批量推理",
    "AITraining": "AI训练",
}

GANTT_START = 2376
GANTT_END = 2399

REGION_GEO = {
    "RegionA": (0.82, 0.55),
    "RegionB": (0.88, 0.42),
    "RegionC": (0.78, 0.38),
    "RegionD": (0.22, 0.48),
    "RegionE": (0.15, 0.62),
    "RegionF": (0.28, 0.72),
}
