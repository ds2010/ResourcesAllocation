from LPb import LPb
import pandas as pd


def load_sp_from_csvs():
    quantiles = [0.05 + 0.1 * i for i in range(10)] 
    sp = []

    for q in quantiles:
        filename = f"testData/res_{q:.2f}.csv"  # 文件名形如 res_0.05.csv
        df = pd.read_csv(filename, header=None)
        sp.append(df.to_numpy())

    return sp

y_total = pd.read_excel("testData/sub2016.xlsx")["valueadded"].sum() # valueadded 15214361
xK_total = pd.read_excel("testData/sub2016.xlsx")["capital"].sum() # capital 15626095
xL_total = pd.read_excel("testData/sub2016.xlsx")["labor"].sum() # labor 66670
xb_total = pd.read_excel("testData/sub2016.xlsx")["CO2"].sum() # GHG 8714138.648227215
N = 400

resource = (xK_total, xL_total, xb_total, y_total, N)
sp = load_sp_from_csvs()
obj = LPb(sp, resource)

print(obj)
print(xb_total  )






