import numpy as np
from pyomo.environ import *
from pyomo.opt import SolverFactory

def to_1d_list(x):
    arr = np.atleast_1d(x)
    return arr.flatten().tolist()

def LPnew(sp, resource, x_init, y_init):
    Q = 10
    xK_total, xL_total = resource

    # 1. 参数向量化、批量化处理
    alpha, betaK, betaL = [
        [to_1d_list(arr[:, i]) for arr in sp]
        for i in range(3)
    ]
    # 构造主索引 (q, i)
    index_set = [(q, i) for q in range(Q) for i in range(len(y_init[q]))]

    # 2. 提前批量构造参数字典，避免lambda多次索引list
    y_dict = {(q, i): y_init[q][i] for q in range(Q) for i in range(len(y_init[q]))}
    xK_dict = {(q, i): x_init[q][i][0] for q in range(Q) for i in range(len(x_init[q]))}
    xL_dict = {(q, i): x_init[q][i][1] for q in range(Q) for i in range(len(x_init[q]))}
    dxK_bounds_dict = {k: (-0.1 * xK_dict[k], 0.3 * xK_dict[k]) for k in index_set}
    dxL_bounds_dict = {k: (-0.1 * xL_dict[k], 0.3 * xL_dict[k]) for k in index_set}

    # 3. 建模
    model = ConcreteModel("Resource allocation: New LP Model")

    model.QI = Set(dimen=2, initialize=index_set)
    model.y_init = Param(model.QI, initialize=y_dict)
    model.xK_init = Param(model.QI, initialize=xK_dict)
    model.xL_init = Param(model.QI, initialize=xL_dict)

    def dxK_bounds(model, q, i): return dxK_bounds_dict[(q, i)]
    def dxL_bounds(model, q, i): return dxL_bounds_dict[(q, i)]
    model.dy = Var(model.QI, domain=Reals)
    model.dxK = Var(model.QI, domain=Reals, bounds=dxK_bounds)
    model.dxL = Var(model.QI, domain=Reals, bounds=dxL_bounds)

    # 4. 目标函数
    model.objective = Objective(
        expr=sum(model.dy[q, i] for (q, i) in model.QI),
        sense=maximize
    )

    # 5. 技术约束批量化生成，提升构建速度。构造三元组索引(q, i, h)
    tech_index = [(q, i, h) for q in range(Q)
                                for i in range(len(y_init[q]))
                                for h in range(len(alpha[q]))]
    model.QIH = Set(dimen=3, initialize=tech_index)
    def tech_rule(model, q, i, h):
        return (
            model.y_init[q, i] + model.dy[q, i] <= alpha[q][h]
             + betaK[q][h] * (model.xK_init[q, i] + model.dxK[q, i])
             + betaL[q][h] * (model.xL_init[q, i] + model.dxL[q, i])
        )
    model.tech = Constraint(model.QIH, rule=tech_rule)

    # 6. 资源约束
    model.resK = Constraint(
        expr=sum(model.dxK[q, i] for (q, i) in model.QI) <= 0.01 * xK_total)
    model.resL = Constraint(
        expr=sum(model.dxL[q, i] for (q, i) in model.QI) <= 0.01 * xL_total)

    # 7. 求解器调用与解状态检查
    SolverFactory("mosek").solve(model, tee=True) 

    return value(model.objective)
