# **pyqalloc**ation

*A Python Package for Quantile-Based Resource Allocation*

[English](README.md) · [数学模型](docs/models.md) · [完整示例](examples) · [参考文献](#参考文献)

**pyqalloc**ation 支持任意数量的投入、分位组和决策单元。可以用凸分位数回归（CQR）估计生产函数，也可以传入已有的分段线性生产函数，在资源约束下最大化产出或在给定产出目标下最小化排放。固定单元数量时求解线性规划（LP），允许退出时求解混合整数线性规划（MILP）。

## 安装与运行

在 Python 3.10 或更高版本的虚拟环境里，进入项目根目录运行

```bash
python -m pip install .
python examples/quickstart.py
python examples/decompose_gain.py
python examples/paper_scenarios.py
```

安装时会自动获取 NumPy、Pyomo 和 HiGHS。示例使用合成数据，可以在本地直接运行。若已配置 MOSEK，可给拟合和优化函数传入 `solver="mosek"`。

## 从观测数据到资源配置

```python
import numpy as np
import pyqallocation as pyqalloc

x = np.repeat([1, 2, 3], 3)[:, None]
y = np.array([2, 4, 6, 3, 6, 9, 4, 8, 12])
fit = pyqalloc.fit_quantiles(y, x, quantiles=3)

groups = fit.groups
counts = np.bincount(groups, minlength=len(fit.quantiles))
pooled = pyqalloc.maximize_output(fit.planes, x.sum(axis=0), units=counts)
adjusted = pyqalloc.reallocate(fit.planes, x, y, groups)

print(pooled.objective)     # 允许组内和跨组配置时的最大总产出
print(adjusted.objective)   # 相对观测总产出的变化
print(adjusted.inputs - x)  # 各企业的投入变化，顺序与 x 一致
```

多投入数据每行对应一家企业，例如 `x = np.column_stack((capital, labor))`。默认使用 0.05、0.15、…、0.95 共十个分位点，也可传入严格递增的分位点列表。拟合结果包含每组的支撑超平面 `planes`、残差矩阵 `residuals` 和从 0 开始的组号 `groups`。

| 原函数 | 新接口 | `objective` 的含义 |
| --- | --- | --- |
| `LP` | `maximize_output` | 给定投入上限，最大化总产出 |
| `LPb` | `minimize_emissions` | 给定最低总产出和排放上限，最小化总排放 |
| `LPnew` | `reallocate` | 固定企业组别和调整范围，最大化总产出相对观测值的变化 |
| `LPbnew` | `reallocate_emissions` | 在投入调整范围和最低总产出约束下，最小化总排放 |

四个接口都返回投入 `inputs`、产出 `outputs`、组号 `groups` 和运营状态 `active`。排放模型另有 `emissions`。前两个模型的虚拟单元按组排列，后两个模型保留观测行序。求解不可行或无界时抛出 `pyqalloc.OptimizationError`。

## 允许退出和仅限组内配置

默认允许跨分位组流动，所有单元保留，投入总量可以有剩余。下例接上面的拟合结果，按实际组别汇总投入，允许单元退出，剩余投入只能在原组内使用。

```python
budgets = np.zeros((len(counts), x.shape[1]))
np.add.at(budgets, groups, x)
plan = pyqalloc.maximize_output(
    fit.planes, x.sum(axis=0), units=counts,
    group_resources=budgets, allow_exit=True,
)
print(plan.objective)
print(np.bincount(plan.groups[plan.active], minlength=len(counts)))
```

| 资源流动范围 | `group_resources` |
| --- | --- |
| 所有单元共享投入总量 | `None`，默认 |
| 分位组各自使用指定的预算 | 形状为“组数 × 投入数”的矩阵 |
| 各组预算相同 | `"equal"`，每组上限为总资源的 1/Q |
| 以各组初始投入合计为上限 | `"observed"`，适用于两个基于观测值的再配置函数 |

`use_all=True` 要求用完预算。退出单元的投入、产出和排放归零，结果仍保留该行。同组且条件相同的虚拟单元可以互换，最优退出数量无法识别具体企业。若要对应原始单元，可用 `pyqalloc.reallocate(fit.planes, x, y, groups, group_resources="observed", allow_exit=True)`，投入调整范围只约束存续单元。设置 `change_bounds=None` 可取消调整范围。

## 自定义投入与单元约束

四个优化函数均接受 `constraints=pyqalloc.AllocationConstraints(...)`。下面的示例使用三种投入。每个单元最多使用各项供给的 60%，第三项投入必须介于第一项的 0.5 倍和 2 倍之间。列号从 0 开始。

```python
limits = pyqalloc.AllocationConstraints(
    max_shares=[0.6, 0.6, 0.6],
    input_ratios=[(2, 0, 0.5, 2)],
)
result = pyqalloc.maximize_output(
    [[[-1, 2, 1, 1]], [[-2, 1, 2, 1]]],
    resources=[10, 8, 6], units=[2, 2], allow_exit=True, constraints=limits,
)
```

- `frictions` 可按投入列或按单元设置资源损耗率。损耗率为 0.05 时，每配置 1 单位消耗 1.05 单位预算。
- `weights` 的每一行定义一个单元集合或一组权重，可跨越多个分位组。用 `active_bounds` 约束加权运营数量，用 `input_caps` 约束加权投入总量。
- `budgeted_inputs` 可在全局、无退出模型中取消某列的总量约束，可能导致问题无界。若要固定某列投入，请给 `reallocate` 或 `reallocate_emissions` 传入各列调整范围，例如 `change_bounds=[(0, 0), (-0.1, 0.3)]`。

LP 和 MILP 默认使用 HiGHS。已配置其他本地求解器时也可传入 `solver="mosek"`、`solver="mosek_persistent"` 或 `solver="gurobi"`。详见[通用模型](docs/models.md)和[两篇论文的应用示例](examples/paper_scenarios.py)。

## 选择拟合方法

`fit_quantiles` 默认在样本量不超过 800 时使用常规 CQR，从 801 条开始使用加速算法。可以用 `method="cqr"` 或 `method="large"` 手动指定，用 `fit.method` 查看实际使用的方法。两个拟合函数也可以独立调用。

```python
standard = pyqalloc.fit_quantiles_cqr(y, x, quantiles=3)
accelerated = pyqalloc.fit_quantiles_large(y, x, quantiles=3)
```

## 分组与结果解读

**1. 企业数与组别。** 原来的 `LP` 和 `LPb` 每组都取 `ceil(N / Q)` 家企业。原示例中 400 家分 10 组恰好整除。若有 401 家，模型就会算成 410 家。新接口传入总数时把余数依次分给前几组，也可直接传各组实际数量。使用不等距分位点时，建议明确传入组规模。即使分位点等距，按残差分出的组也可能大小不同。

**2. 残差分组。** 原规则统计每家企业有几个正残差，分配到相邻的较高分位点，最高组封顶。新接口默认将不大于 `1e-8` 的残差视为非正。使用 `pyqalloc.assign_groups(fit.residuals, tol=0)` 可恢复严格的正号判断。不同分位点分别拟合，曲线有可能交叉。程序检测到样本点上的交叉时会发出警告，建议检查残差矩阵再解释分组。

**3. 总资源和调整范围。** `LPnew` 允许每种投入的净增加量达到给定总量的 1%。新接口默认把观测总量作为上限，允许剩余。若要扩大供给，使用 `resources=1.01 * x.sum(axis=0)`。每家企业的每项投入默认可减少 10% 或增加 30%，初始为零的投入仍为零。原模型允许最终产出为负，新接口默认约束最终产出非负，仍允许产出下降。

**4. 再配置收益。** 观测产出与拟合值之间存在差额，即便投入不变，`reallocate` 的目标值也可能非零。用 `change_bounds=(0, 0)` 再求解一次，从调整后的目标值中扣掉固定投入时的目标值，即可得到同一技术和资源上限下的再配置增量。[两家企业的算例](examples/decompose_gain.py) 展示了如何分解。

| 情景 | 总产出 | 相对上一情景的变化 |
| --- | ---: | ---: |
| 观测数据 | 37 | — |
| 投入固定，按拟合生产函数计算 | 40 | +3 |
| 允许重新配置，总投入上限不变 | 41 | +1 |
| 额外放宽 1% 的投入上限 | 41.5 | +0.5 |

**5. 排放假设。** 原 `LPb` 的目标函数最小化排放。拟合时将排放放在最后一列，例如 `np.column_stack((capital, labor, co2))`。排放的非负斜率意味着增加排放可以放宽生产上限。若零排放时其他投入已经足以满足产出目标，模型可能得到零排放。解释结果时需要判断该技术假设是否符合行业实际。

**6. 带调整约束的排放模型。** 调用 `reallocate_emissions(planes, x, y, groups)` 时，`x` 只含普通投入，平面最后一列是排放斜率。默认最低总产出为观测总产出，排放上限可通过 `emission_cap` 指定。允许退出时须指定排放上限，退出单元的排放为零。

## 使用原来的估计结果

如果已有 `res_*.csv`，可直接读取系数。以下代码假设工作目录中有 `testData` 文件夹，每个文件依次存放截距、资本斜率和劳动斜率。示例中的投入总量和企业数需替换成与估计数据一致的值。

```python
import numpy as np
from pyqallocation.legacy import LP, LPb, LPnew, LPbnew

levels = (np.arange(10) + 0.5) / 10
sp = [np.loadtxt(f"testData/res_{q:.2f}.csv", delimiter=",", ndmin=2) for q in levels]
objective = LP(sp, (100, 80, 400))
```

原始 `loc.csv` 的组号从 1 开始，传入新接口前用 `np.loadtxt("testData/loc.csv", ndmin=1).astype(int) - 1` 转换。兼容接口仍返回单个数值，保留向上取整、额外 1% 资源和允许负产出等原设定。原来的部分脚本先将系数保留六位小数再去重，新实现只去除完全相同的行。复现已有结果时，建议直接使用保存的系数和组号。

`pyqalloc.LPbnew(sp, (K, L, B, Y), x_init, y_init)` 保留原脚本的设定。`x_init` 按组存放每行的资本、劳动和排放。`K` 和 `L` 限制投入净增加量，`B`、`Y` 仅保留参数位置。最低总产出取自 `y_init` 的合计值，单个产出可为负。要设置最终投入上限、总排放上限或其他产出目标，请用 `reallocate_emissions`。

## 参考文献

Dai 等（2025）提出分位数资源配置模型。Dai 等（2026）将该方法用于中国 284 个城市的资源再配置反事实分析。请根据研究内容引用相应论文。[下载 BibTeX](docs/references.bib)

1. Dai, S., Kuosmanen, N., Kuosmanen, T., & Liesiö, J. (2025). [Optimal resource allocation: Convex quantile regression approach](https://doi.org/10.1016/j.ejor.2025.01.003). *European Journal of Operational Research, 324*(1), 221–230.
2. Dai, S., Kuosmanen, T., & Liao, Z. (2026). [Quantifying potential gains from efficient resource reallocation: A counterfactual analysis of economic growth in 284 Chinese cities](https://doi.org/10.1016/j.econmod.2026.107501). *Economic Modelling, 157*, 107501.

本项目采用 [MIT 许可证](LICENSE)。
