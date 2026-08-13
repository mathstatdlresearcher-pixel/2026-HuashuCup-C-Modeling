# -*- coding: utf-8 -*-
"""Shared constants for 2026 Huashu Cup Problem C."""
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJ_ROOT / "src"
DATA_DIR = PROJ_ROOT / "data"
OUTPUTS = PROJ_ROOT / "outputs"
DOCS = PROJ_ROOT / "docs"

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TASK_TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
MAIN_END = 2399
TEST_START, TEST_END = 2376, 2399
SETTLEMENT = 2406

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
REGION_COLORS = {
    "RegionA": "#2563EB",
    "RegionB": "#0891B2",
    "RegionC": "#059669",
    "RegionD": "#D97706",
    "RegionE": "#DC2626",
    "RegionF": "#7C3AED",
}
