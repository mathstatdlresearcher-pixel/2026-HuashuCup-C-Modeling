# -*- coding: utf-8 -*-
"""问题1 · GPU 需求统计 / 短期预测 / 基础算力调度 — 全局配置."""
from pathlib import Path

Q_DIR = Path(__file__).resolve().parent
SRC_ROOT = Q_DIR.parent
PROJ_ROOT = SRC_ROOT.parent
DATA_DIR = PROJ_ROOT / "data"
OUT_ROOT = PROJ_ROOT / "outputs" / "q1"
PKG_ROOT = OUT_ROOT
RES_DIR = OUT_ROOT / "results"
FIG_DIR = OUT_ROOT / "figures"
DOC_DIR = PROJ_ROOT / "docs"
STATS_RES = RES_DIR / "stats"
STATS_FIG = FIG_DIR / "stats"
FORECAST_RES = RES_DIR / "forecast_sarima_smooth_compare"
FORECAST_FIG = FIG_DIR / "forecast_sarima_smooth_compare"
COMPARE_RES = RES_DIR / "forecast_smooth24_algo_compare"
COMPARE_FIG = FIG_DIR / "forecast_smooth24_algo_compare"
SCHED_RES = RES_DIR / "schedule"

for d in (RES_DIR, FIG_DIR, DOC_DIR, STATS_RES, STATS_FIG, FORECAST_RES, FORECAST_FIG, COMPARE_RES, COMPARE_FIG, SCHED_RES):
    d.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TASK_TYPES = ["RealTimeInference", "BatchInference", "AITraining"]

TRAIN_END = 2351
VAL_START, VAL_END = 2352, 2375
TEST_START, TEST_END = 2376, 2399
RETRAIN_END = 2375
HORIZON = 24
MAIN_END = 2399
CLOSURE_START, CLOSURE_END = 2400, 2405
SETTLEMENT_HOUR = 2406

SCHED_W_SLA = 10.0
SCHED_W_WAIT = 1.0
SCHED_W_MIG = 0.1
SCHED_W_LAT = 0.01

FIG_DPI = 220
THEME = {
    "bg": "#FFFFFF",
    "panel": "#FAFBFC",
    "grid": "#E6EAF0",
    "text": "#1A2332",
    "muted": "#5B6B7C",
    "accent": "#2563EB",
    "accent2": "#DC2626",
    "accent3": "#059669",
    "accent4": "#D97706",
    "accent5": "#7C3AED",
    "accent6": "#0891B2",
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

TASK_CN = {
    "RealTimeInference": "实时推理",
    "BatchInference": "批量推理",
    "AITraining": "AI训练",
}

REGION_CN = {
    "RegionA": "东部高负荷A",
    "RegionB": "东部综合B",
    "RegionC": "东部边缘C",
    "RegionD": "西部算力D",
    "RegionE": "光伏富集E",
    "RegionF": "风电富集F",
}
