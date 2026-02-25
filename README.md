# EAR Momentum — 個股特定動能量化實作

基於 [Gérard & Jehl (2025)](https://doi.org/10.1080/0015198X.2025.xxxxx) 論文，實作盈餘公告動能 (EAR Momentum) 策略回測系統。

## 快速開始

```powershell
# 1. 執行 setup 腳本（建立虛擬環境 + 安裝套件）
.\setup.bat

# 2. 啟動虛擬環境
.\.venv\Scripts\activate

# 3. 快速測試（5 檔股票、5 年）
python main.py --tickers AAPL,MSFT,GOOGL,AMZN,META --start 2020-01-01 --end 2024-12-31

# 4. 完整 S&P 500 回測
python main.py --start 2010-01-01 --end 2025-12-31
```

## 指標說明

| 因子 | 說明 |
|---|---|
| **EAR_12M** | 過去 12 個月所有盈餘公告窗口 (t-1 to t+3) 的市場調整累積報酬加總 |
| **Mom_12_1** | 傳統動能：過去 12 個月總報酬，跳過最近 1 個月 |
| **exEAR** | 非盈餘動能：總報酬扣除 EAR 窗口報酬 |

## 輸出

所有結果輸出至 `output/` 目錄：

- `cumulative_returns.png` — 三策略累積報酬走勢圖
- `quintile_returns.png` — 分組年化報酬柱狀圖
- `rolling_sharpe.png` — 滾動 12 月夏普比率
- `drawdown.png` — 水下圖（回撤）
- `performance_summary.csv` — 績效總表
- `factor_correlations.csv` — 因子相關矩陣
- `crisis_drawdowns.csv` — 危機期間回撤分析

## 專案架構

```
config.py        — 參數設定
data_loader.py   — 數據下載 & 快取
factors.py       — 因子計算 (EAR, Mom, exEAR)
backtest.py      — 回測引擎
analysis.py      — 統計分析 & 視覺化
main.py          — 主程式 (CLI)
setup.bat        — 環境設定腳本
```

## 注意事項

- 數據來源為 `yfinance`（免費），僅包含現存上市公司，**倖存者偏差無法完全排除**
- 完整 S&P 500 回測首次下載約需 30-60 分鐘（API rate limit）
- 所有中間數據快取於 `data/` 目錄，可重複使用
