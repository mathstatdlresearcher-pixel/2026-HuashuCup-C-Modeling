# 2026 华数杯 C 题 · 面向算电协同的多目标调度优化

本仓库是 C 题四问的完整工程：根目录只留一个入口 `main.py`，各问源码按功能分包，数值与图在 `outputs/`，解题文档在 `docs/`。

**不要直接运行各问内部的 `pipeline.py`。** 一律从项目根目录调用 `python main.py q1|q2|q3|q4`。

---

## 目录

1. [一分钟上手](#一分钟上手)
2. [`main.py` 怎么工作](#mainpy-怎么工作)
3. [命令一览（每一问怎么跑）](#命令一览每一问怎么跑)
4. [目录总览](#目录总览)
5. [赛题数据](#赛题数据)
6. [问题1 · 文件与跑法](#问题1--gpu-需求统计短期预测与基础调度)
7. [问题2 · 文件与跑法](#问题2--碳感知算电协同调度)
8. [问题3 · 文件与跑法](#问题3--储能协同优化)
9. [问题4 · 文件与跑法](#问题4--算储电联合优化)
10. [解题 Markdown 在哪里](#解题-markdown-在哪里)
11. [输出约定](#输出约定)
12. [正式结果口径](#正式结果口径)

---

## 一分钟上手

环境建议 Python ≥ 3.10（本机常用 `D:\Anaconda3\envs\Pytorch\python.exe`）。

```powershell
cd "E:\2026年第七届华数杯数学建模竞赛赛题\2026-Huashu-Cup"
pip install -r requirements.txt

# 已有结果、只重绘图（快，推荐日常）
python main.py q1 --viz-only
python main.py q2 --viz-only
python main.py q3 --viz-only
python main.py q4 --viz-only

# 从零完整复现（慢：Q1 预测、Q2 全量调度、Q4 五万任务）
python main.py q1 --all
python main.py q2 --fast
python main.py q3
python main.py q4 --fast
```

`--viz-only` 只读 `outputs/*/results/` 里已算好的 CSV/JSON 重绘图，**不会改正式数值**。论文口径以仓库里现成结果为准；除非要复现求解过程，不要轻易去掉 `--viz-only` / `--fast`。

---

## `main.py` 怎么工作

`main.py` 是唯一对外入口，本身不算模型。流程：

1. 第一个参数必须是 `q1` / `q2` / `q3` / `q4`。
2. 把 `src/` 和 `src/qN/` 插入 `sys.path`，保证 `from config import ...`、`from data import ...` 能解析到**这一问**的包（各问都有同名 `config` / `data`，必须隔离）。
3. 把后面的参数转交给 `src/qN/pipeline.py`，用 `runpy` 当 `__main__` 执行。

因此：

| 你在终端写的 | 实际执行的 |
|--------------|------------|
| `python main.py q1 --all` | `src/q1/pipeline.py --all` |
| `python main.py q2 --viz-only` | `src/q2/pipeline.py --viz-only` |
| `python main.py q4 --fast` | `src/q4/pipeline.py --fast` |

漏写问号会打印帮助后退出：

```text
python main.py
```

各问内部的 `config.py` 负责路径：`data/`、`outputs/qN/`、`docs/`。改数据或输出目录只改对应问的 `config.py`。

---

## 命令一览（每一问怎么跑）

### 问题1

| 命令 | 做什么 | 耗时 |
|------|--------|------|
| `python main.py q1` | 统计 + Greedy/MIP 调度（默认） | 中 |
| `python main.py q1 --stats` | 只做六区域 × 三类任务统计与统计图 | 快 |
| `python main.py q1 --forecast` | 只跑 SARIMA × Smooth-6/12/24 | 慢 |
| `python main.py q1 --forecast-compare` | 只跑 Smooth-24 下 SARIMA / Ridge / RF / XGBoost | 慢 |
| `python main.py q1 --schedule` | 只跑 2376–2399 的 Greedy vs MIP | 中 |
| `python main.py q1 --all` | 上面四项全做 | 很慢 |
| `python main.py q1 --viz-only` | 用已有调度表重绘甘特/利用率/迁移/总览 | 快 |

### 问题2

| 命令 | 做什么 | 耗时 |
|------|--------|------|
| `python main.py q2` | Baseline + CarbonAware 全量调度，并做 Pareto 权重扫描 | 很慢 |
| `python main.py q2 --fast` | 同上，但跳过 Pareto 扫描（推荐复现） | 慢 |
| `python main.py q2 --viz-only` | 读 `outputs/q2/results/` 重绘静态图、交互 HTML、指标表 | 快 |

### 问题3

任务调度固定，只优化储能充放电。

| 命令 | 做什么 | 耗时 |
|------|--------|------|
| `python main.py q3` | Baseline / 消融 / LP / 统一规则 / Proposed，出图+评价 | 中 |
| `python main.py q3 --baseline-only` | 只回放数据里的基准充放电 | 快 |
| `python main.py q3 --viz-only` | 读已有 `hourly_*.csv` 重绘图与策略分析 | 快 |

### 问题4

默认（不加 `--full-matrix`）就是八方法对比，这是论文主实验。

| 命令 | 做什么 | 耗时 |
|------|--------|------|
| `python main.py q4` | 五万任务八方法对比 + 主图 | 很慢 |
| `python main.py q4 --fast` | 抽 15 000 条任务做同样对比 | 中 |
| `python main.py q4 --full-matrix` | 碳约束 × 电价 × 新能源全场景矩阵 + MOEA/D | 极慢 |
| `python main.py q4 --full-matrix --fast --skip-moead` | 子样本场景矩阵，跳过进化搜索 | 慢 |
| `python main.py q4 --viz-only` | 读对比表与场景 CSV 重绘 | 快 |

`--moead-pop` / `--moead-gen` 只在 `--full-matrix` 且未 `--skip-moead` 时生效。

---

## 目录总览

```
2026-Huashu-Cup/
├── main.py                  # 唯一入口：转发到 src/qN/pipeline.py
├── requirements.txt
├── pyproject.toml
├── README.md                # 本文件
├── data/                    # 赛题 xlsx，只读
├── src/
│   ├── common/              # 六区域名、任务类型、配色（跨问常量）
│   ├── q1/ … q4/            # 各问实现，见下文
├── outputs/q1 … q4/
│   ├── results/             # csv / json / xlsx
│   ├── figures/             # png（白底）
│   └── interactive/         # 仅 Q2：Plotly HTML
└── docs/
    ├── Q1.md … Q4.md        # 各问短说明（入口与主结果）
    ├── papers/q1 … q4/      # 完整方法/解题报告（写论文用）
    └── 运行后可能生成的评价表（见文档地图）
```

`src/qN/` 每一问都是同一套骨架：

| 文件 | 角色 |
|------|------|
| `config.py` | 路径、时段、权重、配色。改参数先看这里 |
| `pipeline.py` | 本问编排：读数据 → 求解/评价 → 写盘 → 出图。由 `main.py` 调用 |
| 其余子目录 | 按功能分包，不要在问根目录再堆脚本 |

---

## 赛题数据

全部在 `data/`，各问 `data` 包按需读取，不要改原始表。

| 文件 | 用途 |
|------|------|
| `workload_trace.xlsx` | 50 000 条任务：到达、类型、GPU、时长、源区域、时延上限 |
| `GPU_information.xlsx` | 六区域 GPU 容量、PUE、功率上限 |
| `network_latency.xlsx` | 区域间时延 |
| `region_time_data.xlsx` | 逐时电价、碳强度、新能源、非 AI 负荷 |
| `power_mapping.xlsx` | 三类任务 GPU 功率 (MW / 等效 GPU) |
| `storage_information.xlsx` | 储能容量、SOC、充放功率与效率（Q3/Q4） |

时段约定（各问 `config.py` 一致）：主时段到 **2399**，测试/调度窗 **2376–2399**，结清 **2400–2405**，**2406** 为结算时刻、不再占容量。

---

## 问题1 · GPU 需求统计、短期预测与基础调度

源码：`src/q1/`  
结果：`outputs/q1/results/`、`outputs/q1/figures/`

小问一：历史需求统计 + 短期预测。正式预测模型是 **SARIMA × Smooth-24**。  
小问二：对 2376–2399 实际到达的 **538** 条任务做基础调度（不计电价/碳/储能）。正式方案是 **MIP（scipy milp + HiGHS）**，Greedy 作对照。

### 建议跑法

```powershell
python main.py q1                 # 日常：统计 + 调度
python main.py q1 --viz-only      # 只重绘调度图（甘特为全量 538 条细条）
python main.py q1 --all           # 含预测与算法对比，较慢
```

### 每个文件做什么

| 路径 | 功能 |
|------|------|
| `config.py` | 数据/输出路径，训练/验证/测试切分，调度目标权重，配色 |
| `pipeline.py` | 按 flag 调用统计、预测、对比、调度；摘要写到 `outputs/q1/results/schedule/`；出调度图 |
| `data/__init__.py` | 读 xlsx，补 `Duration_h`、`GPU_Hours`，组装 GPU/时延/功率表 |
| `stats/__init__.py` | 小问一统计：区域/类型/小时/日周周期/不均衡，写 `outputs/q1/results/stats/` 并出统计图 |
| `forecast/sarima.py` | SARIMA × 平滑窗 6/12/24；正式取 Smooth-24；写预测曲线与指标 |
| `forecast/compare.py` | 同一 Smooth-24 下对比 SARIMA / Ridge / RF / XGBoost |
| `schedule/greedy.py` | 可行（区域 × 开工时刻）上的贪心：SLA → 等待 → 迁移 → 拥塞 |
| `schedule/mip.py` | 0-1 指派 MIP：每任务选一个可行方案，容量约束，加权目标 |
| `viz/__init__.py` | 甘特（全量细条）、GPU 利用率热力、迁移 OD、Greedy vs MIP、总览 `00_q1_overview.png` |

读代码顺序建议：`pipeline.py` → `config.py` → `schedule/mip.py` → `forecast/sarima.py` → `viz`。

### 本问关键输出

- 调度表：`outputs/q1/results/schedule/q1_schedule_2376_2399.csv`（正式 MIP）
- 甘特：`outputs/q1/figures/08_schedule_gantt.png`
- 预测指标：`outputs/q1/results/forecast_sarima_smooth_compare/`

### 本问文档

| 文件 | 内容 |
|------|------|
| [docs/README.md](docs/README.md) | 各问入口、主结果、Q2/Q3 评价表（合订） |
| [docs/papers/Q1.md](docs/papers/Q1.md) | **解题全文** |

---

## 问题2 · 碳感知算电协同调度

源码：`src/q2/`  
结果：`outputs/q2/`

**不优化储能**（能量平衡里储能项为 0）。决策是每个任务的执行区域 + 开工时刻。Baseline 本地弹性；CarbonAware 用边际能量归因 + TOPSIS，训练任务允许跨区迁移。

### 建议跑法

```powershell
python main.py q2 --fast          # 复现调度，跳过 Pareto
python main.py q2 --viz-only      # 只出图和评价指标表
```

完整 `python main.py q2` 会扫一组权重网格，很慢，论文数字不依赖这次扫描。

### 每个文件做什么

| 路径 | 功能 |
|------|------|
| `config.py` | 权重（成本/碳/新能源/迁移…）、迁移门槛、Pareto 网格、图 DPI |
| `pipeline.py` | 跑 Baseline 与 CarbonAware，可选 Pareto，出静态图 + 交互图 + 指标报告 |
| `data/__init__.py` | 基础设施、电力立方体（电价/碳/新能源/非 AI），碳–价指数 |
| `energy/__init__.py` | 附件1 小时结算（无储能）：购电、弃电、碳、售电 |
| `model/resource.py` | GPU/IT 占用、重叠、可行性 |
| `model/objectives.py` | 候选打分：加权归一化 + TOPSIS |
| `model/scheduler.py` | 分层序贯（实时→批量→训练），候选生成，迁移门槛，可选二遍搜索 |
| `model/pareto.py` | 权重扫描与非支配解 |
| `viz/static.py` | 白底静态图：仪表盘、KPI、Pareto、甘特、桑基等 |
| `viz/sankey.py` | 迁移桑基数据与 Plotly 图 |
| `viz/interactive.py` | HTML 交互图，写到 `outputs/q2/interactive/` |
| `report/metrics.py` | 宽/长指标表、TOPSIS 排名，写 `outputs/q2/results/Q2_评价指标汇总.md` |

读代码顺序：`pipeline.py` → `model/scheduler.py` → `energy` → `model/objectives.py` → `report/metrics.py`。

### 本问文档

| 文件 | 内容 |
|------|------|
| [docs/README.md](docs/README.md) | 入口、主表、评价指标（合订） |
| [docs/papers/Q2.md](docs/papers/Q2.md) | **解题全文** |

---

## 问题3 · 储能协同优化

源码：`src/q3/`  
结果：`outputs/q3/`

**任务调度固定**，只改六区域储能。Proposed = 西部用富余新能源替代网购充电 + 东部高峰放电削峰。对照包括数据 Baseline、GC-Only / Peak-Only 消融、全区统一规则、弱 LP。

### 建议跑法

```powershell
python main.py q3
python main.py q3 --viz-only
```

### 每个文件做什么

| 路径 | 功能 |
|------|------|
| `config.py` | 分区策略参数 `REGION_STRATEGY`、碳权重、输出路径 |
| `pipeline.py` | 加载数据 → 跑全部算法 → 主表 → 出图 → 策略分析 Markdown |
| `data/__init__.py` | 逐时 IT/设施/新能源/电价 + 储能参数 + Baseline 充放序列 |
| `energy/__init__.py` | 附件1 结算（含充放电） |
| `model/storage.py` | SOC 递推、按小时回放 `HourlyDispatch` |
| `model/optimizer.py` | Proposed：在 Baseline 上做 RE 替代充电与削峰，避免“虚假零购电” |
| `model/lp.py` | 对照 LP（统一参数、偏购电），弱于 Proposed |
| `eval/metrics.py` | 系统/分区指标、Baseline 回放、对比表 |
| `eval/compare.py` | 多算法编排与 `methods_*.csv` |
| `eval/strategy.py` | 策略说明 + 储能四维影响，写 `outputs/q3/results/` |
| `viz/__init__.py` | 购电/碳/峰值/SOC/算法总表等静态图 |

读代码顺序：`pipeline.py` → `model/optimizer.py` → `model/storage.py` → `eval/compare.py`。

### 本问文档

| 文件 | 内容 |
|------|------|
| [docs/README.md](docs/README.md) | 入口、主表、对比总表、策略分析（合订） |
| [docs/papers/Q3.md](docs/papers/Q3.md) | **解题全文** |

---

## 问题4 · 算—储—电联合优化

源码：`src/q4/`  
结果：`outputs/q4/`

上层复用 Q2 碳感知调度，下层复用 Q3 分区储能，用 MOEA/D 在策略向量上折中多目标。`core/bridge.py` **隔离加载** `src/q2` 与 `src/q3`（两边都有 `config`/`data`，不能混进同一个 `sys.path`）。

八方法：Baseline、Local-Flex、Carbon-Aware、Storage-Only、Uniform-Joint、Balanced-Joint、Migration-Joint、**Joint-Proposed**。

### 建议跑法

```powershell
python main.py q4 --fast          # 15 000 任务，验证流程
python main.py q4 --viz-only      # 用已有对比表出图（论文图）
# python main.py q4               # 五万任务全量，很慢
```

### 每个文件做什么

| 路径 | 功能 |
|------|------|
| `config.py` | 碳/电价/新能源情景、预设策略、MOEA/D 规模、Q2/Q3 源码路径 |
| `pipeline.py` | 默认八方法对比；`--full-matrix` 才走场景矩阵 + MOEA/D |
| `core/bridge.py` | 按文件映射 `import_q2` / `import_q3`，避免模块名冲突 |
| `core/joint_data.py` | 拼 JointBundle：任务、电力立方、储能、非 AI 负荷 |
| `core/energy_model.py` | 附件1：AI IT 负荷、总负荷、购电/碳/电费 |
| `core/scheduler_bridge.py` | 把 `PolicyVector` 接到 Q2 调度器（含迁移） |
| `core/storage_joint.py` | 把调度后的 AI 负荷接到 Q3 储能优化 |
| `core/joint_evaluator.py` | 双层评估：调度 → 储能 → 系统指标 |
| `eval/compare.py` | 八方法定义与主表 `comparison_master_table.csv` |
| `eval/metrics.py` | 联合指标（碳、峰值、购电、迁移、RE 利用率等） |
| `solver/moead.py` | MOEA/D，在策略空间搜 Pareto，取折中解 |
| `scenarios/spec.py` | 情景扰动：碳帽、电价机制、新能源波动 |
| `scenarios/policies.py` | 情景 × 预设策略组合 |
| `viz/pro.py` | 八方法主图（柱、雷达、热力、小时净购等） |
| `viz/axes.py` | 情景轴图（碳约束/电价/新能源） |
| `report/final.py` | 敏感性切片；生成稿写到 `outputs/q4/results/`（不覆盖 papers 定稿） |

读代码顺序：`pipeline.py` → `eval/compare.py` → `core/joint_evaluator.py` → `core/bridge.py` → `solver/moead.py`。

### 本问文档

| 文件 | 内容 |
|------|------|
| [docs/README.md](docs/README.md) | 入口与主结果（合订） |
| [docs/papers/Q4.md](docs/papers/Q4.md) | **解题全文** |

---

## 解题 Markdown 在哪里

只保留两类文档：

| 用途 | 文件 |
|------|------|
| 各问入口、主结果、Q2/Q3 评价表（合订） | [docs/README.md](docs/README.md) |
| Q1 解题全文 | [docs/papers/Q1.md](docs/papers/Q1.md) |
| Q2 解题全文 | [docs/papers/Q2.md](docs/papers/Q2.md) |
| Q3 解题全文 | [docs/papers/Q3.md](docs/papers/Q3.md) |
| Q4 解题全文 | [docs/papers/Q4.md](docs/papers/Q4.md) |

能量平衡公式口径见赛题附件；代码实现分别在 `src/q2/energy/`、`src/q3/energy/`、`src/q4/core/energy_model.py`。

运行 `main.py` 若再写出 Markdown，一律放到 `outputs/qN/results/`，不会再往 `docs/` 根目录拆文件。写论文请用 `docs/papers/Q1.md` … `Q4.md`。

---

## 输出约定

| 位置 | 内容 |
|------|------|
| `outputs/qN/results/` | 调度表、小时能量、指标 CSV/JSON |
| `outputs/qN/figures/` | 白底 PNG；总览图编号从 `00` 或 `01` 起 |
| `outputs/q2/interactive/` | Plotly HTML |
| `docs/README.md` | 各问入口、主结果、评价表合订 |
| `docs/papers/Q1.md` … `Q4.md` | 每问一篇定稿解题报告 |

图名与问内 `viz` 模块一一对应，改图先改对应 `viz`，再 `python main.py qN --viz-only`。

---

## 正式结果口径

以下数字来自仓库内已保存的求解结果，`--viz-only` 不会改变它们。

| 问 | 正式方法 | 主结果 |
|----|----------|--------|
| Q1 预测 | SARIMA · Smooth-24 | 合计 GPU R² **0.9324**，RMSE **10.20**，MAPE **1.23%** |
| Q1 调度 | MIP（HiGHS） | 538/538，目标 **27.36**（Greedy 27.80），SLA=0，迁移 0.37% |
| Q2 | CarbonAware vs Baseline | AI 购电/碳 **8.22×10³ / 8.85 → 0 / 0**；RE 利用率 67.91%→**69.02%**；迁移 **24**；TOPSIS **0.76** |
| Q3 | Proposed vs Baseline | 购电 **-26.7%**，碳 **-30.5%**，单区峰值网购 **-40.3%** |
| Q4 | Joint-Proposed vs Baseline | 碳 **-21.9%**，峰值 **-60.6%**（参考情景 Medium \| TOU \| Baseline） |

共享常量（区域名、任务类型、中文名、配色）在 `src/common/constants.py` 与 `src/common/theme.py`；各问 `config.py` 会再备一份，避免跨问 import 串台。
