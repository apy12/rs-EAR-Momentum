"""
EAR Momentum — Backtesting Engine
===================================
Portfolio sorting, long-short construction, turnover, and perf metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

import config


# ────────────────────────────────────────────────────────────────────
# 1. Sort into quantile portfolios
# ────────────────────────────────────────────────────────────────────
def sort_portfolios(
    factor_panel: pd.DataFrame,
    factor_col: str,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """
    At each rebalance date, rank stocks by *factor_col* and assign
    to 1..n_groups (1 = lowest, n_groups = highest / winners).

    Returns the panel with an added column ``group_{factor_col}``.
    """
    panel = factor_panel.dropna(subset=[factor_col]).copy()
    group_col = f"group_{factor_col}"

    def _assign(df: pd.DataFrame) -> pd.Series:
        try:
            return pd.qcut(
                df[factor_col], q=n_groups, labels=False, duplicates="drop"
            ) + 1  # 1-indexed
        except ValueError:
            return pd.Series(np.nan, index=df.index)

    panel[group_col] = panel.groupby("date", group_keys=False).apply(_assign)
    return panel


# ────────────────────────────────────────────────────────────────────
# 2. Compute equal-weight portfolio returns
# ────────────────────────────────────────────────────────────────────
def compute_portfolio_returns(
    panel_with_groups: pd.DataFrame,
    prices: pd.DataFrame,
    factor_col: str,
    n_groups: int = config.N_GROUPS,
) -> pd.DataFrame:
    """
    Compute monthly equal-weight returns for each quantile portfolio
    and the long-short (top − bottom) portfolio.

    Returns
    -------
    DataFrame indexed by period-end date with columns Q1…Qn, Long_Short.
    """
    group_col = f"group_{factor_col}"
    panel = panel_with_groups.dropna(subset=[group_col]).copy()
    panel[group_col] = panel[group_col].astype(int)

    # Compute forward 1-month returns for each stock
    rebal_dates = sorted(panel["date"].unique())

    records = []
    for i in range(len(rebal_dates) - 1):
        current_date = rebal_dates[i]
        next_date = rebal_dates[i + 1]

        slice_ = panel[panel["date"] == current_date]

        group_returns = {}
        for g in range(1, n_groups + 1):
            members = slice_[slice_[group_col] == g]["ticker"].tolist()
            if not members:
                group_returns[f"Q{g}"] = np.nan
                continue

            # Forward return: next_date price / current_date price − 1
            valid = [t for t in members if t in prices.columns]
            if not valid:
                group_returns[f"Q{g}"] = np.nan
                continue

            p_start = prices.loc[:current_date, valid].iloc[-1]
            p_end = prices.loc[:next_date, valid].iloc[-1]

            rets = (p_end / p_start - 1).dropna()
            group_returns[f"Q{g}"] = rets.mean() if len(rets) > 0 else np.nan

        # Long-short
        top = group_returns.get(f"Q{n_groups}", np.nan)
        bot = group_returns.get("Q1", np.nan)
        if pd.notna(top) and pd.notna(bot):
            group_returns["Long_Short"] = top - bot
        else:
            group_returns["Long_Short"] = np.nan

        group_returns["date"] = next_date
        records.append(group_returns)

    result = pd.DataFrame(records).set_index("date")
    return result


# ────────────────────────────────────────────────────────────────────
# 3. Turnover
# ────────────────────────────────────────────────────────────────────
def compute_turnover(
    panel_with_groups: pd.DataFrame,
    factor_col: str,
    n_groups: int = config.N_GROUPS,
) -> dict:
    """
    Compute one-way annualized turnover for the top and bottom groups.
    """
    group_col = f"group_{factor_col}"
    panel = panel_with_groups.dropna(subset=[group_col]).copy()
    panel[group_col] = panel[group_col].astype(int)

    rebal_dates = sorted(panel["date"].unique())
    turnovers = {"top": [], "bottom": []}

    for i in range(1, len(rebal_dates)):
        prev = panel[panel["date"] == rebal_dates[i - 1]]
        curr = panel[panel["date"] == rebal_dates[i]]

        for label, gid in [("top", n_groups), ("bottom", 1)]:
            prev_set = set(prev[prev[group_col] == gid]["ticker"])
            curr_set = set(curr[curr[group_col] == gid]["ticker"])
            if not prev_set and not curr_set:
                continue
            union = prev_set | curr_set
            changed = len(prev_set.symmetric_difference(curr_set))
            if union:
                turnovers[label].append(changed / (2 * len(union)))

    result = {}
    for label in ["top", "bottom"]:
        if turnovers[label]:
            monthly = np.mean(turnovers[label])
            result[f"{label}_annual_turnover"] = monthly * 12
        else:
            result[f"{label}_annual_turnover"] = np.nan

    return result


# ────────────────────────────────────────────────────────────────────
# 4. Performance metrics
# ────────────────────────────────────────────────────────────────────
def compute_performance(returns: pd.Series) -> dict:
    """
    Annualized return, volatility, Sharpe, max drawdown.
    Assumes monthly returns.
    """
    returns = returns.dropna()
    if len(returns) < 2:
        return {
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }

    ann_ret = (1 + returns).prod() ** (12 / len(returns)) - 1
    ann_vol = returns.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()

    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


# ────────────────────────────────────────────────────────────────────
# 5. Run full backtest for one factor
# ────────────────────────────────────────────────────────────────────
def run_backtest(
    factor_panel: pd.DataFrame,
    prices: pd.DataFrame,
    factor_col: str,
    n_groups: int = config.N_GROUPS,
) -> dict:
    """
    Complete backtest pipeline for a single factor.

    Returns dict with keys:
      - portfolio_returns: DataFrame
      - performance: dict  (for Long_Short)
      - turnover: dict
    """
    print(f"\n[backtest] Running backtest for factor: {factor_col}")
    panel = sort_portfolios(factor_panel, factor_col, n_groups)
    port_ret = compute_portfolio_returns(panel, prices, factor_col, n_groups)
    perf = compute_performance(port_ret["Long_Short"])
    turn = compute_turnover(panel, factor_col, n_groups)

    print(f"  Ann. Return : {perf['ann_return']:.2%}")
    print(f"  Sharpe      : {perf['sharpe']:.2f}")
    print(f"  Max Drawdown: {perf['max_drawdown']:.2%}")

    return {
        "portfolio_returns": port_ret,
        "performance": perf,
        "turnover": turn,
    }
