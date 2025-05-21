import pandas as pd
import numpy as np
from pystoned import CQER


# get unique shadow prices
def unique_row(a):
    a = np.ascontiguousarray(a)
    unique_a = np.unique(a.view([('', a.dtype)]*a.shape[1]))
    return unique_a.view(a.dtype).reshape((unique_a.shape[0], a.shape[1]))

# 读取数据
df = pd.read_excel('testData/sub2016.xlsx', sheet_name='Sheet1')

y = df["valueadded"]
x1 = df["capital"]
x2 = df["labor"]
x3 = df["CO2"].values
x = np.column_stack((x1, x2, x3)) 

res = []
for i in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
    model = CQER.CQR(y, x, tau=i, z=None, cet = CQER.CET_ADDI, fun = CQER.FUN_PROD, rts = CQER.RTS_VRS)
    model.optimize()
    alpha = model.get_alpha().reshape(-1, 1)
    beta = model.get_beta()
    res = np.concatenate((alpha, beta), axis=1)
    np.savetxt(f'testData/res_{i}.csv', unique_row(np.round(res, 6)), delimiter=',')
