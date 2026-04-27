import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import linregress
import yfinance as yf
import pingouin as pg
stock= "AAPL"
market= "^GSPC"
event_dates= [
    "2024-05-02",
    "2024-08-01",
    "2024-10-31",
    "2025-01-30",
    "2025-05-01",
    "2025-08-01"
]
DOWNLOAD= False
if DOWNLOAD:
    data_stock= yf.download(stock, start="2023-01-01", end="2025-10-01", auto_adjust=True)
    data_market= yf.download(market, start="2023-01-01", end="2025-10-01", auto_adjust=True)
    data_stock.to_csv("data/newstock.csv")
    data_market.to_csv("data/newmarket.csv")
else:
    data_stock= pd.read_csv("data/newstock.csv", header=[0,1], index_col=0, parse_dates=True)
    data_market= pd.read_csv("data/newmarket.csv", header=[0,1], index_col=0, parse_dates=True)

stock_prices= data_stock["Close"].squeeze()
market_prices= data_market["Close"].squeeze()
stock_returns= stock_prices.pct_change().dropna()
market_returns= market_prices.pct_change().dropna()
df= pd.concat([stock_returns, market_returns], axis=1)
df.columns= ["stock", "market"]
result= linregress(df["stock"], df["market"])
alpha= result.intercept
beta= result.slope
#intercept trova il valore della y quando x=0, slope trova il valore della y al cambiare della x
df["expected"]= alpha + beta * df["market"]
df["abnormal"]= df["expected"]- df["stock"]
window= 5
all_events= []
for event in event_dates:
    event= pd.to_datetime(event)
    event_idx= df.index.get_indexer([event], method="nearest")[0]
    event_window= df.iloc[event_idx - window: event_idx + window + 1].copy()
    event_window["t"]= range(-window, window + 1)
    event_window= event_window[["t", "abnormal"]]
    all_events.append(event_window)

all_events_df= pd.concat(all_events)
mean_abnormal=all_events_df.groupby("t")["abnormal"].mean()
mean_CAR= mean_abnormal.cumsum()
plt.style.use("seaborn-v0_8")
fig, ax= plt.subplots(figsize=(10,5))
ax.plot(mean_CAR.index, mean_CAR.values, linewidth=2, color="blue")
ax.set_xlabel("date")
ax.set_ylabel("mean CAR")
ax.set_title("mean cumulative abnormal returns")
ax.axvline(0, color="red", linestyle="--", label="event")
ax.axhline(0, linestyle="--")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
ttest_all= pg.ttest(mean_abnormal, 0)
print(ttest_all)
post_event= mean_abnormal[mean_abnormal.index >= 0]
ttest_event= pg.ttest(post_event, 0)
print(ttest_event)