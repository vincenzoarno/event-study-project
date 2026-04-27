import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import linregress
stock= "AAPL"
market= "^GSPC"
import pandas as pd
import yfinance as yf

stock = "AAPL"
market = "^GSPC"
DOWNLOAD = False

if DOWNLOAD:
    data_stock = yf.download(stock, start="2023-01-01", end="2024-06-01", auto_adjust=False)
    data_market = yf.download(market, start="2023-01-01", end="2024-06-01", auto_adjust=False)

    data_stock.to_csv("data/stock.csv")
    data_market.to_csv("data/market.csv")
else:
    data_stock = pd.read_csv("data/stock.csv", header=[0, 1], index_col=0, parse_dates=True)
    data_market = pd.read_csv("data/market.csv", header=[0, 1], index_col=0, parse_dates=True)

stock_prices = data_stock["Close"].squeeze()
market_prices = data_market["Close"].squeeze()

stock_returns = stock_prices.pct_change().dropna()
market_returns = market_prices.pct_change().dropna()

df = pd.concat([stock_returns, market_returns], axis=1)
df.columns = ["stock", "market"]

print(df.head())
#calcoliamo la regressione cioè come si muove apple rispetto che al mercato
result= linregress(df["market"], df["stock"])
alpha= result.intercept
beta= result.slope
#beta=1 titolo=mercato, beta>1 titolo>mercato, BETA<1 titolo<mercato, alpha>0 extra rendimento medio
print("Alpha:", alpha)
print("Beta:", beta)
df["expected"]= alpha + beta * df["market"]
df["abnormal"]= df["stock"] - df["expected"]
#positivo= meglio del previsto, negativo= peggio del previsto
print(df["abnormal"])
event_date="2024-05-02"
event_window= df.loc["2024-04-25":"2024-05-10"].copy()
event_window["CAR"]= event_window["abnormal"].cumsum()
plt.style.use("seaborn-v0_8")
fig,ax= plt.subplots(figsize=(10,5))
ax.plot(event_window.index, event_window["CAR"], color="blue",linewidth=2)
ax.axvline(pd.to_datetime(event_date), color="red",linestyle="--",label="Event")
ax.axhline(0, linestyle="--")
ax.set_xlabel("date")
ax.set_ylabel("CAR")
ax.set_title("cumulative abnormal returns(CAR)")
plt.xticks(rotation=45)
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
fig.savefig("output/CAR.png", dpi=300)
import pingouin as pg
t_test= pg.ttest(df["abnormal"],0)
print(t_test)
