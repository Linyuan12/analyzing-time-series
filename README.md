# 📊 Time Series Diagnostics / 时间序列诊断

>  Comprehensive diagnostic analysis of time series data before forecasting  
>  用于在预测前分析时间序列数据特征的完整诊断工具集


[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

---

## 📖 简介 / Introduction

分析时间序列数据特征的技能，自动识别数据中的模式、趋势和异常。将复杂的分析功能封装为可重用的技能单元，使 AI 能够轻松执行专业的数据分析任务。

Time series analysis is widely used in finance, industrial monitoring, healthcare, and more. This skill automates feature extraction, pattern recognition, and anomaly detection — lowering the barrier for data analysis.

**适用场景 / Use Cases：**
- 📈 金融数据预测（股价、交易量）
- 🏭 工业监控（传感器数据、设备状态）
- 🌡️ 环境数据（温度、空气质量）
- 📊 业务指标（销售额、用户活跃度）

---

## 🚀 快速开始 / Quick Start

### 1️⃣ 运行诊断 / Run Diagnostics

```bash
python scripts/diagnose.py data.csv --output-dir results/
```

**功能 / Features：**
- 自动检测列名（日期列 + 数值列）
- 执行所有统计测试和分析
- 输出 `diagnostics.json`（完整指标）和 `summary.txt`（人类可读摘要）

**可选参数 / Options：**
```bash
--date-col NAME        # 指定日期列名（默认自动检测）
--value-col NAME       # 指定数值列名（默认自动检测）
--output-dir PATH      # 输出目录（默认：diagnostics/）
--seasonal-period N    # 指定季节周期（默认自动检测）
```

### 2️⃣ 生成图表 / Generate Plots（可选）

```bash
python scripts/visualize.py data.csv --output-dir results/
```

在 `results/plots/` 中创建诊断图表，建议在 `diagnose.py` 之后运行以确保 ACF/PACF 图与平稳性结果同步。

### 3️⃣ 解读结果 / Interpret Results

查看 `summary.txt` 并参考 [`references/interpretation.md`](references/interpretation.md) 了解：
- ✅ 数据是否可预测？
- ✅ 是否平稳？需要多少差分？
- ✅ 是否存在季节性？周期是多少？
- ✅ 是否存在趋势？方向如何？
- ✅ 是否需要数据转换？

---

## 📁 输入格式 / Input Format

CSV 文件需包含两列：

| 列类型 | 说明 | 示例列名 |
|--------|------|----------|
| **日期列** | 时间戳或日期 | `date`, `timestamp`, `time` |
| **数值列** | 待分析的数值 | `value`, `sales`, `temperature` |

**示例数据 / Example：**
```csv
date,value
2024-01-01,123.5
2024-01-02,125.8
2024-01-03,122.1
```

---

## 📂 输出文件 / Output Files

```
results/
├── diagnostics.json       # 所有测试结果和统计数据
├── summary.txt            # 总结
├── diagnostics_state.json # 用于图表同步的内部状态
└── plots/
    ├── timeseries.png         # 时间序列图
    ├── histogram.png          # 直方图
    ├── rolling_stats.png      # 滚动统计
    ├── box_by_dayofweek.png   # 按星期几分组
    ├── box_by_month.png       # 按月份分组
    ├── box_by_quarter.png     # 按季度分组
    ├── acf_pacf.png           # ACF/PACF 图
    ├── decomposition.png      # 分解图
    └── lag_scatter.png        # 滞后散点图
```

---

## 📊 诊断内容 / Diagnostics Coverage

| 分析维度 | 测试/方法 | 输出指标 |
|----------|-----------|----------|
| **平稳性** | ADF, KPSS | p 值、差分阶数建议 |
| **季节性** | 分解分析 | 季节强度、周期检测 |
| **趋势** | STL 分解 | 趋势强度、方向 |
| **可预测性** | Ljung-Box 检验 | 自相关性、白噪声检测 |
| **转换建议** | Box-Cox | Lambda 值、推荐转换 |

详细解读指南见 [`references/interpretation.md`](references/interpretation.md)

---

## 🛠️ 依赖 / Dependencies

```bash
pip install pandas numpy matplotlib statsmodels scipy
```

| 包 | 用途 |
|----|------|
| `pandas` | 数据处理 |
| `numpy` | 数值计算 |
| `matplotlib` | 图表绘制 |
| `statsmodels` | 统计测试 |
| `scipy` | 科学计算 |

---



