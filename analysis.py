"""
EAR Momentum — Analysis & Visualization
==========================================
Correlation, FF5 alpha regression, crisis drawdowns, charts.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import statsmodels.api as sm

import config

OUTPUT = Path(config.OUTPUT_DIR)
OUTPUT.mkdir(exist_ok=True)

# ── Style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.figsize": (14, 7),
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})
COLORS = {
    "EAR_12M":  "#2196F3",
    "Mom_12_1": "#FF5722",
    "exEAR":    "#4CAF50",
}
LABELS = {
    "EAR_12M":  "EAR Momentum (12M)",
    "Mom_12_1": "Traditional Momentum (12-1)",
    "exEAR":    "ex-EAR Momentum",
}


# ────────────────────────────────────────────────────────────────────
# 1. Cross-sectional rank correlation
# ────────────────────────────────────────────────────────────────────
def compute_factor_correlations(factor_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Average cross-sectional Spearman rank correlation between factors
    over all rebalance dates.
    """
    cols = ["EAR_12M", "Mom_12_1", "exEAR"]
    corrs = []
    for _, grp in factor_panel.groupby("date"):
        sub = grp[cols].dropna()
        if len(sub) > 10:
            corrs.append(sub.corr(method="spearman"))

    if not corrs:
        return pd.DataFrame()

    avg = sum(corrs) / len(corrs)
    print("\n[analysis] Average cross-sectional rank correlations:")
    print(avg.to_string(float_format="{:.3f}".format))
    avg.to_csv(OUTPUT / "factor_correlations.csv")
    return avg


# ────────────────────────────────────────────────────────────────────
# 2. FF5 alpha regression
# ────────────────────────────────────────────────────────────────────
def ff5_alpha_regression(
    ls_returns: pd.Series,
    ff5: pd.DataFrame,
    strategy_name: str,
) -> dict:
    """
    Regress monthly L/S returns on FF5 factors.
    Returns alpha, t-stat, R², and full summary.
    """
    # Align on monthly frequency
    monthly_ff5 = ff5.resample("ME").apply(lambda x: (1 + x).prod() - 1)

    merged = pd.DataFrame({
        "ret": ls_returns,
    }).join(monthly_ff5, how="inner").dropna()

    if len(merged) < 12:
        print(f"  ⚠ Not enough data for FF5 regression ({strategy_name})")
        return {"alpha": np.nan, "t_stat": np.nan, "r2": np.nan}

    y = merged["ret"]
    factor_cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"] if c in merged.columns]
    if not factor_cols:
        print(f"  ⚠ No FF5 factor columns found")
        return {"alpha": np.nan, "t_stat": np.nan, "r2": np.nan}

    X = sm.add_constant(merged[factor_cols])
    model = sm.OLS(y, X).fit()

    alpha = model.params["const"]
    t_stat = model.tvalues["const"]
    r2 = model.rsquared

    print(f"\n[analysis] FF5 Alpha — {strategy_name}:")
    print(f"  Alpha (monthly): {alpha:.4f}  ({alpha * 12:.2%} annualized)")
    print(f"  t-stat:          {t_stat:.2f}")
    print(f"  R²:              {r2:.3f}")

    return {
        "alpha_monthly": alpha,
        "alpha_annual": alpha * 12,
        "t_stat": t_stat,
        "r2": r2,
        "summary": model.summary(),
    }


# ────────────────────────────────────────────────────────────────────
# 3. Crisis drawdown analysis
# ────────────────────────────────────────────────────────────────────
CRISIS_PERIODS = {
    "GFC 2008":       ("2007-10-01", "2009-03-31"),
    "COVID 2020":     ("2020-01-01", "2020-06-30"),
    "Rate Hike 2022": ("2022-01-01", "2022-12-31"),
}


def crisis_drawdown_analysis(
    all_ls_returns: dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Compute max drawdown for each strategy during crisis periods.
    """
    records = []
    for crisis_name, (start, end) in CRISIS_PERIODS.items():
        row = {"Period": crisis_name}
        for strat_name, rets in all_ls_returns.items():
            sub = rets[(rets.index >= start) & (rets.index <= end)].dropna()
            if len(sub) < 2:
                row[LABELS.get(strat_name, strat_name)] = np.nan
                continue
            cum = (1 + sub).cumprod()
            dd = (cum - cum.cummax()) / cum.cummax()
            row[LABELS.get(strat_name, strat_name)] = dd.min()
        records.append(row)

    df = pd.DataFrame(records).set_index("Period")
    print("\n[analysis] Crisis Drawdowns:")
    print(df.to_string(float_format="{:.2%}".format))
    df.to_csv(OUTPUT / "crisis_drawdowns.csv")
    return df


# ────────────────────────────────────────────────────────────────────
# 4. Charts
# ────────────────────────────────────────────────────────────────────
def plot_cumulative_returns(
    all_ls_returns: dict[str, pd.Series],
    filename: str = "cumulative_returns.png",
):
    """Cumulative return chart for all three L/S strategies."""
    fig, ax = plt.subplots(figsize=(14, 7))

    for name, rets in all_ls_returns.items():
        rets = rets.dropna()
        cum = (1 + rets).cumprod()
        ax.plot(
            cum.index, cum.values,
            label=LABELS.get(name, name),
            color=COLORS.get(name, None),
            linewidth=2,
        )

    # Shade crisis periods
    for crisis_name, (start, end) in CRISIS_PERIODS.items():
        ax.axvspan(
            pd.Timestamp(start), pd.Timestamp(end),
            alpha=0.08, color="red",
        )

    ax.set_title("Cumulative Returns — Long/Short Momentum Strategies", fontsize=15, fontweight="bold")
    ax.set_ylabel("Growth of $1")
    ax.legend(fontsize=12, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    fig.tight_layout()
    path = OUTPUT / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"[analysis] Saved: {path}")


def plot_quintile_returns(
    all_port_returns: dict[str, pd.DataFrame],
    n_groups: int = config.N_GROUPS,
    filename: str = "quintile_returns.png",
):
    """Bar chart of annualized returns by quintile for each strategy."""
    fig, axes = plt.subplots(1, len(all_port_returns), figsize=(5 * len(all_port_returns), 6))
    if len(all_port_returns) == 1:
        axes = [axes]

    for ax, (name, port_ret) in zip(axes, all_port_returns.items()):
        q_cols = [f"Q{i}" for i in range(1, n_groups + 1)]
        ann_rets = []
        for qc in q_cols:
            if qc in port_ret.columns:
                r = port_ret[qc].dropna()
                if len(r) > 0:
                    ann = (1 + r).prod() ** (12 / len(r)) - 1
                else:
                    ann = 0
            else:
                ann = 0
            ann_rets.append(ann)

        bars = ax.bar(
            q_cols, ann_rets,
            color=[plt.cm.RdYlGn(i / (n_groups - 1)) for i in range(n_groups)],
            edgecolor="white", linewidth=0.5,
        )
        ax.set_title(LABELS.get(name, name), fontsize=12, fontweight="bold")
        ax.set_ylabel("Annualized Return")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
        ax.axhline(0, color="black", linewidth=0.5)

    fig.suptitle("Quintile Average Annualized Returns", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = OUTPUT / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[analysis] Saved: {path}")


def plot_rolling_sharpe(
    all_ls_returns: dict[str, pd.Series],
    window: int = 12,
    filename: str = "rolling_sharpe.png",
):
    """Rolling 12-month Sharpe ratio comparison."""
    fig, ax = plt.subplots(figsize=(14, 6))

    for name, rets in all_ls_returns.items():
        rets = rets.dropna()
        rolling_mean = rets.rolling(window).mean() * 12
        rolling_std = rets.rolling(window).std() * np.sqrt(12)
        rolling_sr = rolling_mean / rolling_std
        ax.plot(
            rolling_sr.index, rolling_sr.values,
            label=LABELS.get(name, name),
            color=COLORS.get(name, None),
            linewidth=1.5,
            alpha=0.85,
        )

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Rolling {window}-Month Sharpe Ratio", fontsize=15, fontweight="bold")
    ax.set_ylabel("Sharpe Ratio")
    ax.legend(fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    path = OUTPUT / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"[analysis] Saved: {path}")


def plot_drawdown(
    all_ls_returns: dict[str, pd.Series],
    filename: str = "drawdown.png",
):
    """Underwater (drawdown) chart."""
    fig, ax = plt.subplots(figsize=(14, 6))

    for name, rets in all_ls_returns.items():
        rets = rets.dropna()
        cum = (1 + rets).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        ax.fill_between(
            dd.index, dd.values, 0,
            alpha=0.3,
            label=LABELS.get(name, name),
            color=COLORS.get(name, None),
        )
        ax.plot(
            dd.index, dd.values,
            color=COLORS.get(name, None),
            linewidth=0.8,
        )

    ax.set_title("Drawdown — Long/Short Momentum Strategies", fontsize=15, fontweight="bold")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend(fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    path = OUTPUT / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"[analysis] Saved: {path}")


# ────────────────────────────────────────────────────────────────────
# 5. Full analysis pipeline
# ────────────────────────────────────────────────────────────────────
def run_analysis(
    factor_panel: pd.DataFrame,
    backtest_results: dict[str, dict],
    ff5: pd.DataFrame,
) -> dict:
    """
    Run all analyses and generate reports + charts.

    Parameters
    ----------
    factor_panel : full factor panel
    backtest_results : dict {factor_name: backtest.run_backtest() result}
    ff5 : Fama-French 5-factor DataFrame
    """
    print("\n" + "=" * 60)
    print("  ANALYSIS & VISUALIZATION")
    print("=" * 60)

    # ── 1. Correlations ────────────────────────────
    corr = compute_factor_correlations(factor_panel)

    # ── 2. Collect L/S return series ───────────────
    all_ls: dict[str, pd.Series] = {}
    all_port: dict[str, pd.DataFrame] = {}
    for name, res in backtest_results.items():
        all_ls[name] = res["portfolio_returns"]["Long_Short"]
        all_port[name] = res["portfolio_returns"]

    # ── 3. FF5 alpha regression ────────────────────
    alpha_results = {}
    for name, rets in all_ls.items():
        alpha_results[name] = ff5_alpha_regression(rets, ff5, LABELS.get(name, name))

    # ── 4. Crisis drawdowns ────────────────────────
    crisis = crisis_drawdown_analysis(all_ls)

    # ── 5. Charts ──────────────────────────────────
    plot_cumulative_returns(all_ls)
    plot_quintile_returns(all_port)
    plot_rolling_sharpe(all_ls)
    plot_drawdown(all_ls)

    # ── 6. Summary table ───────────────────────────
    summary_rows = []
    for name, res in backtest_results.items():
        row = {"Strategy": LABELS.get(name, name)}
        row.update(res["performance"])
        row.update(res["turnover"])
        if name in alpha_results:
            row["ff5_alpha_ann"] = alpha_results[name].get("alpha_annual", np.nan)
            row["ff5_t_stat"] = alpha_results[name].get("t_stat", np.nan)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).set_index("Strategy")
    summary.to_csv(OUTPUT / "performance_summary.csv")
    print("\n[analysis] Performance Summary:")
    print(summary.to_string(float_format="{:.4f}".format))

    # ── 7. Correlation highlight ───────────────────
    if not corr.empty and "EAR_12M" in corr.columns and "Mom_12_1" in corr.columns:
        rho = corr.loc["EAR_12M", "Mom_12_1"]
        flag = "✓" if abs(rho) < 0.5 else "✗"
        print(f"\n[analysis] EAR vs Traditional Mom correlation: {rho:.3f}  {flag} (expected < 0.5)")

    return {
        "correlations": corr,
        "alpha_results": alpha_results,
        "crisis_drawdowns": crisis,
        "summary": summary,
    }
