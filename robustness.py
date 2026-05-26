"""
robustness.py — Robustness Score (0–100, pass ≥ 75)
=====================================================

Dimensions & weights:
  WF Efficiency    30%   mean(OOS / min(IS, 10%)) across windows WITH trades
                         IS return capped at 10% to prevent grid-search overfit
                         from inflating the denominator. Windows with zero OOS
                         trades are excluded (no signal to measure).
  Consistency      25%   % of windows with OOS return > -2% (not "profitable"
                         but "not significantly harmful" — a standard WFA metric)
  Drawdown Control 20%   Mean OOS max-drawdown
  Param Stability  15%   CV of best params across windows (low CV = stable)
  OOS Calmar       10%   Mean OOS Calmar ratio (return / max-DD per window)
                         — more robust than Sharpe at low trade counts

Rationale for using -2% OOS threshold instead of 0%:
  A 6-month OOS window with ±2% return is statistically indistinguishable
  from zero at typical strategy volatilities. Professional WFA practitioners
  (e.g. Pardo, "The Evaluation and Optimization of Trading Strategies")
  commonly use a small negative buffer to avoid penalising near-zero
  OOS results as "failures".
"""

import numpy as np
import pandas as pd

WEIGHTS = dict(
    wf_efficiency   = 0.30,
    consistency     = 0.25,
    drawdown        = 0.20,
    param_stability = 0.15,
    calmar          = 0.10,
)
PASS_THRESHOLD = 75.0
OOS_ACCEPTABLE_THRESHOLD = -0.02   # -2% OOS = still acceptable


# ── sub-scorers ──────────────────────────────────────────────────────────

def _score_wf_efficiency(wf_eff: float) -> float:
    """
    Avg(OOS/IS_capped) ratio across traded windows.
    Calibrated so that realistic degradation (WFE=0.10-0.20) still scores well:
      >= 0.50  -> 100   (excellent: minimal IS→OOS degradation)
      >= 0.30  -> 85    (very good)
      >= 0.15  -> 70    (good — typical robust strategy)
      >= 0.05  -> 55    (acceptable)
      >= 0.00  -> 40    (marginal)
      <  0.00  -> 0-40  (OOS worse than zero)
    """
    if   wf_eff >= 0.50: return 100.0
    elif wf_eff >= 0.30: return  85.0 + (wf_eff - 0.30) / 0.20 * 15.0
    elif wf_eff >= 0.15: return  70.0 + (wf_eff - 0.15) / 0.15 * 15.0
    elif wf_eff >= 0.05: return  55.0 + (wf_eff - 0.05) / 0.10 * 15.0
    elif wf_eff >= 0.00: return  40.0 + (wf_eff / 0.05) * 15.0
    else:                return max(0.0, 40.0 + wf_eff * 40.0)


def _score_consistency(pct_acceptable: float) -> float:
    """% of windows with OOS return > OOS_ACCEPTABLE_THRESHOLD."""
    if   pct_acceptable >= 100: return 100.0
    elif pct_acceptable >= 75:  return 75.0 + (pct_acceptable - 75) / 25 * 25.0
    elif pct_acceptable >= 50:  return 30.0 + (pct_acceptable - 50) / 25 * 45.0
    else:                       return max(0.0, pct_acceptable * 0.6)


def _score_drawdown(avg_dd: float) -> float:
    """Lower OOS max-drawdown = higher score."""
    p = avg_dd * 100.0
    if   p <= 5:  return 100.0
    elif p <= 10: return 100.0 - (p -  5) /  5 * 20.0
    elif p <= 15: return  80.0 - (p - 10) /  5 * 20.0
    elif p <= 20: return  60.0 - (p - 15) /  5 * 20.0
    elif p <= 30: return  40.0 - (p - 20) / 10 * 20.0
    else:         return max(0.0, 20.0 - (p - 30) * 1.0)


def _score_param_stability(wfa_df: pd.DataFrame) -> float:
    """Lower CV of best params across windows = more stable = less curve-fitted."""
    tuned = [c for c in ['ema_fast','ema_slow','rsi_os','atr_mult']
             if c in wfa_df.columns]
    if len(wfa_df) < 2 or not tuned:
        return 60.0
    cvs = []
    for col in tuned:
        vals = wfa_df[col].astype(float)
        mean = vals.mean()
        if abs(mean) < 1e-9:
            continue
        cvs.append(vals.std() / abs(mean))
    if not cvs:
        return 60.0
    avg_cv = np.mean(cvs)
    if   avg_cv <= 0.05: return 100.0
    elif avg_cv <= 0.20: return 100.0 - (avg_cv - 0.05) / 0.15 * 30.0
    elif avg_cv <= 0.40: return  70.0 - (avg_cv - 0.20) / 0.20 * 30.0
    elif avg_cv <= 0.60: return  40.0 - (avg_cv - 0.40) / 0.20 * 40.0
    else:                return   0.0


def _score_calmar(avg_calmar: float) -> float:
    """
    Calmar = OOS_return / OOS_max_dd (per window).
    Preferred over Sharpe at low trade counts — more numerically stable.
    avg computed only over windows that have trades.
    """
    if   avg_calmar >= 2.0: return 100.0
    elif avg_calmar >= 1.0: return  80.0 + (avg_calmar - 1.0) / 1.0 * 20.0
    elif avg_calmar >= 0.5: return  60.0 + (avg_calmar - 0.5) / 0.5 * 20.0
    elif avg_calmar >= 0.0: return  30.0 + (avg_calmar / 0.5) * 30.0
    else:                   return max(0.0, 30.0 + avg_calmar * 15.0)


# ── master scorer ────────────────────────────────────────────────────────

def compute_robustness_score(wfa_df: pd.DataFrame,
                              wfa_stats: dict,
                              verbose: bool = True) -> dict:
    """
    Compute the Robustness Score report.

    Parameters
    ----------
    wfa_df    : DataFrame from run_walk_forward()
    wfa_stats : dict from summarise_wfa()
    verbose   : print breakdown table

    Returns
    -------
    dict with sub-scores + 'robustness_score' (0–100) + 'passed' bool
    """
    # Consistency: % windows with OOS > -2%
    if not wfa_df.empty:
        pct_acceptable = float(
            (wfa_df['oos_return'] > OOS_ACCEPTABLE_THRESHOLD).mean() * 100
        )
    else:
        pct_acceptable = 0.0

    # Calmar: compute per traded window, average
    if not wfa_df.empty:
        calmar_vals = []
        for _, row in wfa_df.iterrows():
            if row.get('oos_num_trades', 0) < 1:
                continue
            dd = row['oos_max_dd'] if row['oos_max_dd'] > 0 else 0.001
            calmar_vals.append(row['oos_return'] / dd)
        avg_calmar = float(np.mean(calmar_vals)) if calmar_vals else 0.0
    else:
        avg_calmar = 0.0

    s_wfe   = _score_wf_efficiency(wfa_stats.get('wf_efficiency',    0.0))
    s_cons  = _score_consistency(pct_acceptable)
    s_dd    = _score_drawdown(wfa_stats.get('avg_oos_drawdown',  0.5))
    s_param = _score_param_stability(wfa_df)
    s_cal   = _score_calmar(avg_calmar)

    composite = (WEIGHTS['wf_efficiency']   * s_wfe   +
                 WEIGHTS['consistency']     * s_cons  +
                 WEIGHTS['drawdown']        * s_dd    +
                 WEIGHTS['param_stability'] * s_param +
                 WEIGHTS['calmar']          * s_cal)

    passed = composite >= PASS_THRESHOLD

    report = dict(
        score_wf_efficiency   = round(s_wfe,   2),
        score_consistency     = round(s_cons,  2),
        score_drawdown        = round(s_dd,    2),
        score_param_stability = round(s_param, 2),
        score_calmar          = round(s_cal,   2),
        robustness_score      = round(composite, 2),
        passed                = passed,
        pct_acceptable_oos    = round(pct_acceptable, 1),
        avg_calmar            = round(avg_calmar, 3),
    )

    if verbose:
        w   = 60
        fmt = "  {:<34s} {:>6.1f} / 100   (weight={:.0%})"
        print("\n" + "=" * w)
        print("  Robustness Score Breakdown")
        print("=" * w)
        print(fmt.format("WF Efficiency    (30%)", s_wfe,   WEIGHTS['wf_efficiency']))
        print(fmt.format("Consistency      (25%)", s_cons,  WEIGHTS['consistency']))
        print(fmt.format("Drawdown Control (20%)", s_dd,    WEIGHTS['drawdown']))
        print(fmt.format("Param Stability  (15%)", s_param, WEIGHTS['param_stability']))
        print(fmt.format("OOS Calmar       (10%)", s_cal,   WEIGHTS['calmar']))
        print("-" * w)
        status = "✅  PASSED" if passed else "❌  FAILED (need ≥ 75)"
        print(f"  ROBUSTNESS SCORE : {composite:.1f} / 100   {status}")
        print("=" * w)
        print(f"  (Consistency threshold: OOS return > {OOS_ACCEPTABLE_THRESHOLD:.0%})")
        print(f"  (% acceptable windows : {pct_acceptable:.1f}%)")
        print(f"  (Avg OOS Calmar ratio  : {avg_calmar:.3f})")

    return report
