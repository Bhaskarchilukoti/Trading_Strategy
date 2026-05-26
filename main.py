"""
main.py — ATMR Strategy Pipeline
==================================
End-to-end pipeline:
  1. Download INFY daily data (2015–today) via yfinance
  2. Full-period backtest with default parameters
  3. Walk-Forward Analysis (24m IS / 6m OOS / 6m step)
  4. Robustness Score calculation
  5. Results summary + charts

Usage:  python main.py
"""

import os, warnings, datetime
warnings.filterwarnings("ignore")

import backtrader as bt
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from strategy     import ATMRStrategy, DEFAULT_PARAMS
from walk_forward import run_walk_forward, summarise_wfa
from robustness   import compute_robustness_score

# ── CONFIG ───────────────────────────────────────────────────────────────
SYMBOL           = "INFY"
START_DATE       = "2015-01-01"
END_DATE         = datetime.date.today().isoformat()
STARTING_CAPITAL = 100_000
COMMISSION       = 0.001        # 0.1% per side
IS_MONTHS        = 24
OOS_MONTHS       = 6
STEP_MONTHS      = 6
OUTPUT_DIR       = "charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Step 1: Download ─────────────────────────────────────────────────────
def download_data():
    print(f"\n{'='*58}")
    print(f"  Downloading {SYMBOL}  {START_DATE} → {END_DATE}")
    print(f"{'='*58}")
    df = yf.download(SYMBOL, start=START_DATE, end=END_DATE,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data for {SYMBOL}. Check ticker and internet.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    print(f"  Bars downloaded  : {len(df)}")
    print(f"  Date range       : {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ── Step 2: Full backtest ─────────────────────────────────────────────────
def run_full_backtest(df):
    print(f"\n{'='*58}")
    print("  Running Full-Period Backtest")
    print(f"{'='*58}")
    cerebro = bt.Cerebro(stdstats=False, runonce=False)
    cerebro.broker.set_cash(STARTING_CAPITAL)
    cerebro.broker.setcommission(commission=COMMISSION)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(ATMRStrategy, **DEFAULT_PARAMS)
    cerebro.addanalyzer(bt.analyzers.DrawDown,     _name="dd")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio,  _name="sharpe",
                        riskfreerate=0.04, annualize=True,
                        timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.TimeReturn,    _name="timeret",
                        timeframe=bt.TimeFrame.Days)
    results  = cerebro.run()
    strat    = results[0]
    end_val  = cerebro.broker.get_value()
    total_return = (end_val - STARTING_CAPITAL) / STARTING_CAPITALgit 
    dd_info  = strat.analyzers.dd.get_analysis()
    max_dd   = dd_info.get("max", {}).get("drawdown", 0.0)
    sh_info  = strat.analyzers.sharpe.get_analysis()
    sharpe   = sh_info.get("sharperatio") or 0.0
    tr_info  = strat.analyzers.trades.get_analysis()
    n_total  = int(tr_info.get("total", {}).get("closed", 0))
    n_won    = int(tr_info.get("won",   {}).get("total",  0))
    n_lost   = int(tr_info.get("lost",  {}).get("total",  0))
    win_rate = (n_won / n_total * 100) if n_total else 0.0
    time_ret = strat.analyzers.timeret.get_analysis()
    m = dict(
        end_value=end_val, total_return=total_return, max_drawdown=max_dd,
        sharpe=sharpe, n_trades=n_total, n_won=n_won, n_lost=n_lost,
        win_rate=win_rate,
        eq_dates=list(time_ret.keys()), eq_rets=list(time_ret.values()),
    )
    print(f"  Starting Capital  : ${STARTING_CAPITAL:>12,.2f}")
    print(f"  Ending Portfolio  : ${end_val:>12,.2f}")
    print(f"  Total Return      : {total_return:.2%}")
    print(f"  Max Drawdown      : {max_dd:.2f} %")
    print(f"  Sharpe Ratio      : {sharpe:.3f}")
    print(f"  Closed Trades     : {n_total}  ({n_won} won / {n_lost} lost)")
    print(f"  Win Rate          : {win_rate:.1f} %")
    return m


# ── Step 3: Charts ───────────────────────────────────────────────────────
def save_charts(df, metrics, wfa_df):
    eq_dates = metrics.get("eq_dates", [])
    eq_rets  = metrics.get("eq_rets",  [])
    if not eq_dates:
        print("  (No return data — charts skipped)")
        return
    eq     = pd.Series(eq_rets, index=pd.to_datetime(eq_dates)).sort_index()
    equity = STARTING_CAPITAL * (1 + eq).cumprod()
    bh_px  = df["Close"].reindex(equity.index, method="ffill")
    bh     = STARTING_CAPITAL * bh_px / bh_px.iloc[0]
    peak   = equity.cummax()
    dd_s   = (equity - peak) / peak * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8),
                                    gridspec_kw={"height_ratios": [3, 1]},
                                    sharex=True)
    fig.suptitle(f"ATMR Strategy — {SYMBOL} "
                 f"({df.index[0].year}–{df.index[-1].year})",
                 fontsize=14, fontweight="bold")
    ax1.plot(equity.index, equity.values, lw=1.6, color="#1f77b4",
             label=f"ATMR  ({metrics['total_return']:.1%})")
    ax1.plot(bh.index, bh.values, lw=1.2, color="#aaa", ls="--",
             label="Buy & Hold")
    ax1.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Equity Curve vs Buy-and-Hold", fontsize=11)
    ax2.fill_between(dd_s.index, dd_s.values, 0, color="#c01717", alpha=0.55)
    ax2.set_ylabel("Drawdown (%)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Drawdown from Peak", fontsize=11)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    p1 = os.path.join(OUTPUT_DIR, "equity_curve.png")
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved : {p1}")

    if not wfa_df.empty:
        fig2, ax = plt.subplots(figsize=(11, 5))
        colors = ["#2ca02c" if r > 0 else "#d62728" for r in wfa_df["oos_return"]]
        ax.bar(wfa_df["window"], wfa_df["oos_return"] * 100,
               color=colors, edgecolor="white", width=0.6)
        ax.axhline(0, color="black", lw=0.9)
        ax.axhline(-2, color="orange", lw=1, ls="--", label="-2% threshold")
        ax.set_xlabel("WFA Window #", fontsize=11)
        ax.set_ylabel("OOS Return (%)", fontsize=11)
        ax.set_title("Walk-Forward Analysis — OOS Return per Window", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        for _, row in wfa_df.iterrows():
            v = row["oos_return"] * 100
            ax.text(row["window"], v + 0.1*(1 if v>=0 else -1),
                    f"{v:.1f}%", ha="center",
                    va="bottom" if v>=0 else "top", fontsize=8)
        plt.tight_layout()
        p2 = os.path.join(OUTPUT_DIR, "wfa_oos_returns.png")
        fig2.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print(f"  Saved : {p2}")


# ── Step 4: Summary ──────────────────────────────────────────────────────
def print_summary(df, metrics, wfa_stats, rob):
    rows = [
        ("Stock Symbol",                SYMBOL),
        ("Backtest Period",             f"{df.index[0].year} – {df.index[-1].year}"),
        ("Starting Capital",            f"${STARTING_CAPITAL:,.0f}"),
        ("Percentage Return on Capital",f"{metrics['total_return']:.2%}"),
        ("Maximum Drawdown",            f"{metrics['max_drawdown']:.2f} %"),
        ("Sharpe Ratio (full period)",  f"{metrics['sharpe']:.3f}"),
        ("Total Closed Trades",         str(metrics['n_trades'])),
        ("Win Rate",                    f"{metrics['win_rate']:.1f} %"),
        ("WFA Windows",                 str(wfa_stats.get('n_windows','N/A'))),
        ("Avg OOS Return (WFA)",        f"{wfa_stats.get('avg_oos_return',0):.2%}"),
        ("% Acceptable OOS Windows",    f"{rob.get('pct_acceptable_oos',0):.1f} %  (OOS > -2%)"),
        ("WF Efficiency",               f"{wfa_stats.get('wf_efficiency',0):.3f}"),
        ("Avg OOS Calmar",              f"{rob.get('avg_calmar',0):.3f}"),
        ("Robustness Score",
         f"{rob['robustness_score']:.1f} / 100  "
         f"{'✅ PASSED' if rob['passed'] else '❌ FAILED'}"),
    ]
    w = 62
    print("\n" + "=" * w)
    print("  RESULTS SUMMARY")
    print("=" * w)
    col = max(len(r[0]) for r in rows) + 2
    for k, v in rows:
        print(f"  {k:<{col}}: {v}")
    print("=" * w)


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    print("\n" + "★" * 58)
    print("  ATMR — Adaptive Trend + Mean-Reversion Hybrid")
    print("  Algorithmic Trading Strategy Backtest")
    print("★" * 58)

    df      = download_data()
    metrics = run_full_backtest(df)

    print(f"\n{'='*58}")
    print(f"  Walk-Forward Analysis  "
          f"(IS={IS_MONTHS}m / OOS={OOS_MONTHS}m / step={STEP_MONTHS}m)")
    print(f"{'='*58}")
    wfa_df    = run_walk_forward(df, is_months=IS_MONTHS, oos_months=OOS_MONTHS,
                                  step_months=STEP_MONTHS,
                                  starting_capital=STARTING_CAPITAL, verbose=True)
    wfa_stats = summarise_wfa(wfa_df, verbose=True)
    rob       = compute_robustness_score(wfa_df, wfa_stats, verbose=True)

    print(f"\n{'='*58}")
    print("  Generating Charts → charts/")
    print(f"{'='*58}")
    save_charts(df, metrics, wfa_df)

    if not wfa_df.empty:
        csv_path = os.path.join(OUTPUT_DIR, "wfa_results.csv")
        wfa_df.to_csv(csv_path, index=False)
        print(f"  Saved : {csv_path}")

    print_summary(df, metrics, wfa_stats, rob)
    print("\n  ✅  Run complete.  Check the charts/ folder for outputs.\n")


if __name__ == "__main__":
    main()
