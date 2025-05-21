import pandas as pd
import numpy as np
from pystoned import CQER


# 读取数据
df = pd.read_excel('testData/sub2016.xlsx', sheet_name='Sheet1')

y = df["valueadded"]
x1 = df["capital"]
x2 = df["labor"]
#x3 = df["CO2"].values
x = np.column_stack((x1, x2)) 

rsd = []
for i in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
    model = CQER.CQR(y, x, tau=i, z=None, cet = CQER.CET_ADDI, fun = CQER.FUN_PROD, rts = CQER.RTS_VRS)
    model.optimize()
    alpha = model.get_alpha().reshape(-1, 1)
    beta = model.get_beta()
    res = np.concatenate((alpha, beta), axis=1)
    np.savetxt(f'testData/res_{i}.csv', res, delimiter=',')
    rsd.append(model.get_positive_residual() - model.get_negative_residual())

rsd = np.asarray(rsd).T

# Define a blank matrix for the results
whichq =np.zeros((len(rsd),2))
loc = np.zeros((len(rsd),1))

# For normal cases
for i in range(len(rsd)):            # First loop on plants
    C = np.zeros((10, 1))            # A vector used for identifying which case the plant belongs to (3 possible cases)
    for j in range(len(rsd[0])):     # Then loop on quantiles to generate vector C
        if rsd[i, j] > 0:
            C[j] = 1

    s = (np.sum(C)).astype(int) # The complement of the sum of vector C
    if s == 10:                      # The residuals are all positive
        whichq[i,:] = [10, 'NaN']
        loc[i,:] = 10
    elif s == 0:                     # The residuals are all negative
        whichq[i,:] = [1, 'NaN']
        loc[i,:] = 1
    else:                            # The residuals are postive or negative
        whichq[i,:] = [s, s+1]
        loc[i,:] = s+1

#np.savetxt("testData/whichqnew.csv", whichq, delimiter=",")
    
np.savetxt("testData/loc.csv", loc, delimiter=",")
