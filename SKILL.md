---
name: analyzing-time-series
description: 时间序列数据的综合诊断分析。当用户提供 CSV 格式的时间序列数据并希望在预测前了解其特征时使用——包括平稳性、季节性、趋势、可预测性分析和转换建议。
---

# 时间序列诊断

用于在预测前分析时间序列数据特征的完整诊断工具集。

## 输入格式

输入的 CSV 文件应包含两列：
- **日期列** - 时间戳或日期（如 `date`、`timestamp`、`time`）
- **数值列** - 待分析的数值（如 `value`、`sales`、`temperature`）


## 工作流程

**步骤 1：运行诊断**

```bash
python scripts/diagnose.py data.csv --output-dir results/
```

运行所有统计测试和分析。输出 `diagnostics.json`（包含所有指标）和 `summary.txt`。列名会自动检测，也可通过 `--date-col` 和 `--value-col` 选项指定。

**步骤 2：生成图表（可选）**

```bash
python scripts/visualize.py data.csv --output-dir results/
```

在 `results/plots/` 中创建诊断图表供视觉检查。在 `diagnose.py` 之后运行，确保 ACF/PACF 图与平稳性结果同步。列名会自动检测，也可通过 `--date-col` 和 `--value-col` 选项指定。

**步骤 3：向用户报告**

总结 `summary.txt` 中的发现并展示相关图表。参考 `references/interpretation.md` 获取指导：
- 数据是否可预测？
- 是否平稳？需要多少差分？
- 是否存在季节性？周期是多少？
- 是否存在趋势？方向如何？
- 是否需要转换？

## 脚本选项

两个脚本都接受以下参数：
- `--date-col NAME` - 日期列名（省略则自动检测）
- `--value-col NAME` - 数值列名（省略则自动检测）
- `--output-dir PATH` - 输出目录（默认：`diagnostics/`）
- `--seasonal-period N` - 季节周期（省略则自动检测）

## 输出文件

```
results/
├── diagnostics.json       # 所有测试结果和统计数据
├── summary.txt            # 总结
├── diagnostics_state.json # 用于图表同步的内部状态
└── plots/
    ├── timeseries.png
    ├── histogram.png
    ├── rolling_stats.png
    ├── box_by_dayofweek.png  # 按星期几分组（如适用）
    ├── box_by_month.png      # 按月份分组（如适用）
    ├── box_by_quarter.png    # 按季度分组（如适用）
    ├── acf_pacf.png
    ├── decomposition.png
    └── lag_scatter.png
```

## 参考资料

参见 `references/interpretation.md` 获取：
- 统计测试阈值和解释
- 按数据频率划分的季节周期指南
- 转换建议

## 依赖项

`pandas`、`numpy`、`matplotlib`、`statsmodels`、`scipy`
