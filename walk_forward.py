"""
walk_forward.py — WFA Engine
"""
import itertools, warnings
import backtrader as bt
import pandas as pd
from dateutil.relativedelta import relativedelta
from strategy import ATMRStrategy, PARAM_GRID

warnings.filterwarnings("ignore")

FIXED_PARAMS = dict(
    rsi_period=14, rsi_ob=65, atr_period=14,
    profit_tgt=0.05, risk_pct=0.015, printlog=False,
)


def _run_bt(df, params, capital=100_000):
    if len(df) < 60:
        return dict(total_return=0, max_drawdown=0, sharpe=0, num_trades=0)
    cerebro = bt.Cerebro(stdstats=False, runonce=False)
    cerebro.broker.set_cash(capital)
    cerebro.broker.setcommission(0.001)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(ATMRStrategy, **params)
    cerebro.addanalyzer(bt.analyzers.DrawDown,    _name='dd')
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sr',
                        riskfreerate=0.04, annualize=True,
                        timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tr')
    res   = cerebro.run()
    st    = res[0]
    end   = cerebro.broker.get_value()
    ret   = (end - capital) / capital
    dd    = st.analyzers.dd.get_analysis().get('max', {}).get('drawdown', 0) / 100
    sr    = st.analyzers.sr.get_analysis().get('sharperatio') or 0.0
    nc    = int(st.analyzers.tr.get_analysis().get('total', {}).get('closed', 0))
    return dict(total_return=ret, max_drawdown=dd, sharpe=sr, num_trades=nc)


def _objective(m):
    if m['num_trades'] < 1:
        return -999.0
    dd = m['max_drawdown'] if m['max_drawdown'] > 0 else 0.001
    calmar = m['total_return'] / dd
    return 0.6 * calmar + 0.4 * (m['sharpe'] or 0.0)


def _optimise(df_is, capital):
    best_score, best_p = -1e9, {}
    for combo in itertools.product(*PARAM_GRID.values()):
        p = dict(zip(PARAM_GRID.keys(), combo))
        p.update(FIXED_PARAMS)
        try:
            m = _run_bt(df_is, p, capital)
        except Exception:
            continue
        sc = _objective(m)
        if sc > best_score:
            best_score = sc
            best_p = dict(p)
            best_p['_is_return'] = m['total_return']
    return best_p


def run_walk_forward(df, is_months=24, oos_months=6, step_months=6,
                     starting_capital=100_000, verbose=True):
    records = []
    start = df.index[0]
    win   = 1
    while True:
        is_end  = start + relativedelta(months=is_months)
        oos_end = is_end + relativedelta(months=oos_months)
        if oos_end > df.index[-1]:
            break
        df_is  = df[(df.index >= start) & (df.index <  is_end)]
        df_oos = df[(df.index >= is_end) & (df.index < oos_end)]
        if len(df_is) < 120 or len(df_oos) < 60:
            start += relativedelta(months=step_months); continue

        if verbose:
            print(f"\n  Window {win}:")
            print(f"    IS : {df_is.index[0].date()} → {df_is.index[-1].date()}  ({len(df_is)} bars)")
            print(f"    OOS: {df_oos.index[0].date()} → {df_oos.index[-1].date()}  ({len(df_oos)} bars)")

        best_p   = _optimise(df_is, starting_capital)
        is_ret   = best_p.pop('_is_return', 0.0)
        oos_m    = _run_bt(df_oos, best_p, starting_capital)

        if verbose:
            print(f"    Best IS params → {best_p}")
            print(f"    IS  return : {is_ret:.2%}")
            print(f"    OOS return : {oos_m['total_return']:.2%}  "
                  f"max_dd={oos_m['max_drawdown']:.2%}  trades={oos_m['num_trades']}")

        records.append(dict(
            window=win,
            is_start=df_is.index[0].date(), is_end=df_is.index[-1].date(),
            oos_start=df_oos.index[0].date(), oos_end=df_oos.index[-1].date(),
            is_return=is_ret, oos_return=oos_m['total_return'],
            oos_max_dd=oos_m['max_drawdown'], oos_sharpe=oos_m['sharpe'],
            oos_num_trades=oos_m['num_trades'],
            ema_fast=best_p.get('ema_fast'), ema_slow=best_p.get('ema_slow'),
            rsi_os=best_p.get('rsi_os'), atr_mult=best_p.get('atr_mult'),
        ))
        win   += 1
        start += relativedelta(months=step_months)

    return pd.DataFrame(records)


def summarise_wfa(wfa_df, verbose=True):
    if wfa_df.empty:
        return dict(avg_oos_return=0, pct_positive_oos=0,
                    wf_efficiency=0, avg_oos_drawdown=0,
                    avg_oos_sharpe=0, n_windows=0)
    wfe = []
    for _, r in wfa_df.iterrows():
        # Skip windows with no OOS trades — no signal to measure
        if r.get('oos_num_trades', 1) < 1:
            continue
        is_ret  = r['is_return']
        oos_ret = r['oos_return']
        if is_ret <= 0:
            # IS was flat/negative: if OOS also flat/neg -> neutral (0)
            # if OOS positive -> good (+1)
            wfe.append(1.0 if oos_ret > 0 else 0.0)
            continue
        # Cap IS return at 10% to prevent grid-search overfit from
        # inflating the denominator and making WFE look tiny
        is_ret_capped = min(is_ret, 0.10)
        ratio = oos_ret / is_ret_capped
        wfe.append(max(-1.0, min(1.0, ratio)))
    stats = dict(
        avg_oos_return   = float(wfa_df['oos_return'].mean()),
        pct_positive_oos = float((wfa_df['oos_return'] > 0).mean() * 100),
        wf_efficiency    = float(pd.Series(wfe).mean()) if wfe else 0.0,
        avg_oos_drawdown = float(wfa_df['oos_max_dd'].mean()),
        avg_oos_sharpe   = float(wfa_df['oos_sharpe'].mean()),
        n_windows        = int(len(wfa_df)),
    )
    if verbose:
        print("\n" + "=" * 55)
        print("  Walk-Forward Analysis Summary")
        print("=" * 55)
        print(f"  Windows evaluated    : {stats['n_windows']}")
        print(f"  Avg OOS return       : {stats['avg_oos_return']:.2%}")
        print(f"  % Positive OOS wins  : {stats['pct_positive_oos']:.1f} %")
        print(f"  WF Efficiency (avg)  : {stats['wf_efficiency']:.3f}")
        print(f"  Avg OOS Max Drawdown : {stats['avg_oos_drawdown']:.2%}")
        print(f"  Avg OOS Sharpe       : {stats['avg_oos_sharpe']:.3f}")
        print("=" * 55)
    return stats
