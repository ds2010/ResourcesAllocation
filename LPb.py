from pyomo.environ import *
from pyomo.opt import SolverFactory
import numpy as np


def to_1d_list(x):
    arr = np.atleast_1d(x)
    return arr.flatten().tolist()


def LPb(sp, resource):

    Q = 10  
    xK_total, xL_total, xb_total, y_total, N = resource

    alpha, betaK, betaL, betab = [
        [ to_1d_list(arr[:, i]) for arr in sp ]
        for i in range(4)
    ]

    model = ConcreteModel("Resource allocation: LPb")
    # index定义
    model.I = Set(initialize=range(ceil(N / Q)))
    model.H = [Set(initialize=range(len(alpha[q]))) for q in range(Q)]

    # 决策变量定义
    model.xK = Var(range(Q), model.I, bounds=(0.0, None))
    model.xL = Var(range(Q), model.I, bounds=(0.0, None))
    model.xb = Var(range(Q), model.I, bounds=(0.0, None))  # 非期望产出
    model.y = Var(range(Q), model.I, bounds=(0.0, None))

    # 目标函数：总产出最大化
    model.objective = Objective(
         expr=sum(model.xb[q, i] for q in range(Q) for i in model.I), 
         sense=minimize
    )

    # 技术约束（逐分位）
    def make_tech_rule(q):
            return lambda model, i, h: model.y[q, i] <= alpha[q][h] + \
                betaK[q][h] * model.xK[q, i] + betaL[q][h] * model.xL[q, i] + betab[q][h] * model.xb[q, i]

    for q in range(Q):
            setattr(model, f"tech{q}", Constraint(model.I, model.H[q], rule=make_tech_rule(q)))

    # 资源约束
    model.resK = Constraint(expr=sum(model.xK[q, i] for q in range(Q) for i in model.I) <= xK_total)
    model.resL = Constraint(expr=sum(model.xL[q, i] for q in range(Q) for i in model.I) <= xL_total)
    model.resY = Constraint(expr=sum(model.y[q, i] for q in range(Q) for i in model.I) >= y_total)
    model.resb = Constraint(expr=sum(model.xb[q, i] for q in range(Q) for i in model.I) <= xb_total)

    # 求解
    SolverFactory("mosek").solve(model, tee=True)

    # 结果整理
    return value(model.objective)
