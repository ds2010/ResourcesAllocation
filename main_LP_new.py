import pandas as pd
import numpy as np
from pyomo.environ import *
from LPnew import LPnew


def load_sp_from_csvs():
    quantiles = [0.05 + 0.1 * i for i in range(10)] 
    sp = []
    for q in quantiles:
        filename = f"testData/res_{q:.2f}.csv"
        df = pd.read_csv(filename, header=None)
        sp.append(df.to_numpy())
    return sp

# 1. 加载和处理原始数据
df0 = pd.read_excel('testData/sub2016.xlsx', sheet_name='Sheet1')
df0 = df0.drop(columns=['CO2', 'id'])
df0 = df0[['capital', 'labor', 'valueadded']]

loc = pd.read_csv("testData/loc.csv", header=None)
df = np.concatenate((np.array(df0), np.array(loc)), axis=1)

group_indices = {}
x_init, y_init = {}, {}
for q in range(1, 11):
    idx = np.where(df[:, 3] == q)[0].tolist()
    group_indices[q-1] = idx
    group_data = df[idx, :]
    x_init[q-1] = group_data[:, 0:2].tolist()   # capital, labor
    y_init[q-1] = group_data[:, 2].tolist()     # valueadded

# 2. 总资源
y_total = df0["valueadded"].sum() # valueadded 15214361
xK_total = df0["capital"].sum() # capital 15626095
xL_total = df0["labor"].sum() # labor 66670
resource = (xK_total, xL_total)

# 3. 加载分位数参数
sp = load_sp_from_csvs()

obj = LPnew(sp, resource, x_init, y_init)
print(obj)







