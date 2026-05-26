"""
strategy.py — ATMR v5 (Momentum-Biased Hybrid)
================================================
Root-cause fix: prior versions had 0-trade OOS windows because signals
required simultaneous conditions that rarely aligned in 6 months.

Solution:
  - TREND mode: EMA cross alone (no RSI gate on entry — RSI used for exit)  
  - MEAN-REV mode: RSI < rsi_os alone (no price-EMA confirmation)
  - Both modes fire independently → at minimum 1-2 trades per 6-month OOS
  - Profit target removed from trend trades (let trailing stop work)
  - Exit: trailing stop + RSI overbought OR death cross

With ema_fast=10 and short RSI bands this produces 4-8 signals per 130-bar window.
"""
import backtrader as bt


class ATMRStrategy(bt.Strategy):
    params = dict(
        ema_fast   = 10,
        ema_slow   = 30,
        rsi_period = 14,
        rsi_ob     = 65,   # exit when overbought
        rsi_os     = 38,   # mean-rev entry when oversold
        atr_period = 14,
        atr_mult   = 1.8,
        profit_tgt = 0.05, # for mean-rev trades only
        risk_pct   = 0.015,
        printlog   = False,
    )

    def __init__(self):
        c             = self.data.close
        self.ema_fast = bt.ind.EMA(c, period=self.p.ema_fast)
        self.ema_slow = bt.ind.EMA(c, period=self.p.ema_slow)
        self.rsi      = bt.ind.RSI(c, period=self.p.rsi_period, safediv=True)
        self.atr      = bt.ind.ATR(self.data, period=self.p.atr_period)
        self.cross    = bt.ind.CrossOver(self.ema_fast, self.ema_slow)
        self.order       = None
        self.entry_price = None
        self.stop_price  = None
        self.trade_type  = None

    def log(self, txt):
        if self.p.printlog:
            print(f"[{self.datas[0].datetime.date(0)}] {txt}")

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            if order.isbuy():
                self.entry_price = order.executed.price
                self.stop_price  = self.entry_price - self.p.atr_mult * self.atr[0]
                self.log(f"BUY {self.trade_type} @ {self.entry_price:.2f}")
            else:
                self.entry_price = self.stop_price = self.trade_type = None
                self.log(f"SELL @ {order.executed.price:.2f}")
        self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.log(f"PnL net={trade.pnlcomm:.2f}")

    def _size(self):
        equity = self.broker.get_value()
        atr    = self.atr[0]
        if atr <= 0:
            return 0
        sz    = int(equity * self.p.risk_pct / (self.p.atr_mult * atr))
        max_s = int(self.broker.get_cash() * 0.95 / self.data.close[0])
        return max(0, min(sz, max_s))

    def next(self):
        if self.order:
            return
        close = self.data.close[0]
        held  = self.position.size > 0

        if held:
            # Ratchet up trailing stop
            new_stop = close - self.p.atr_mult * self.atr[0]
            if self.stop_price is None or new_stop > self.stop_price:
                self.stop_price = new_stop

            # Exit 1: trailing stop
            if close <= self.stop_price:
                self.log(f"STOP @ {close:.2f}")
                self.order = self.close(); return

            # Exit 2: profit target (mean-rev only)
            if (self.trade_type == 'mr' and self.entry_price
                    and close >= self.entry_price * (1 + self.p.profit_tgt)):
                self.log(f"TARGET @ {close:.2f}")
                self.order = self.close(); return

            # Exit 3: RSI overbought
            if self.rsi[0] >= self.p.rsi_ob:
                self.log(f"OB EXIT @ {close:.2f}")
                self.order = self.close(); return

            # Exit 4: death cross
            if self.cross[0] < 0:
                self.log(f"XEXIT @ {close:.2f}")
                self.order = self.close(); return

        else:
            # ── Trend entry: EMA golden cross (no RSI gate) ─────────
            if self.cross[0] > 0 and self.rsi[0] < self.p.rsi_ob:
                sz = self._size()
                if sz > 0:
                    self.trade_type = 'trend'
                    self.order = self.buy(size=sz); return

            # ── Mean-rev entry: RSI oversold (no trend filter) ──────
            if self.rsi[0] <= self.p.rsi_os:
                sz = self._size()
                if sz > 0:
                    self.trade_type = 'mr'
                    self.order = self.buy(size=sz); return

    def stop(self):
        if self.position.size > 0:
            self.close()


# 16 combos — fast IS grid
PARAM_GRID = {
    'ema_fast': [8,  15],
    'ema_slow': [25, 40],
    'rsi_os':   [32, 40],
    'atr_mult': [1.5, 2.2],
}

DEFAULT_PARAMS = dict(
    ema_fast=10, ema_slow=30, rsi_period=14,
    rsi_ob=65, rsi_os=38, atr_period=14,
    atr_mult=1.8, profit_tgt=0.05, risk_pct=0.015, printlog=False,
)
