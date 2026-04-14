"""Risk-aware alpha factor bundle for the Agentic Optimization Framework (AOF).

Produces five normalized features used as the state-space observations fed into
the Layer 2 RL agent.  Each feature is designed to capture a distinct risk
dimension:

  rf_macd_hist   — MACD histogram normalized by its rolling standard deviation.
                   Captures momentum direction and strength.
  rf_rsi         — RSI rescaled to [0, 1].
                   Captures mean-reversion pressure (overbought / oversold).
  rf_volatility  — 20-day rolling return volatility, z-scored over a 252-day
                   look-back.  Captures the current risk regime.
  rf_bb_pctb     — Bollinger %B: 0 = price at lower band, 1 = upper band.
                   Captures price position relative to statistical range.
  rf_vol_ratio   — log(volume / 20-day mean volume).
                   Captures unusual activity / liquidity shifts.

Usage
-----
    from alpha.RiskFactorAlpha import RiskFactorAlpha, FEATURE_COLS

    df = RiskFactorAlpha(ohlcv_df).process()
    state_features = df[FEATURE_COLS]

References
----------
Yu & Chang (2026) — "A hierarchical signal-to-policy learning framework for
risk-aware portfolio optimization."
"""

import numpy as np
import talib.abstract as ta

from alpha.interface import IAlpha
from pandas import DataFrame

# These column names are shared between this module and the RL environment /
# portfolio strategy so that the feature contract is defined in one place.
FEATURE_COLS = [
    "rf_macd_hist",
    "rf_rsi",
    "rf_volatility",
    "rf_bb_pctb",
    "rf_vol_ratio",
]


class RiskFactorAlpha(IAlpha):
    """Five-feature risk-aware alpha bundle for AOF Layer 1.

    All output columns are clipped to [-10, 10] so that rare extreme values do
    not dominate the neural-network inputs.

    Parameters
    ----------
    dataframe : DataFrame
        Standard OHLCV DataFrame (columns: open, high, low, close, volume).
    metadata : dict, optional
        Freqtrade pair metadata (passed through to IAlpha).
    macd_fast : int
        MACD fast EMA period.
    macd_slow : int
        MACD slow EMA period.
    macd_signal : int
        MACD signal line EMA period.
    rsi_period : int
        RSI look-back window.
    bb_period : int
        Bollinger Bands SMA period.
    vol_window : int
        Rolling window for volatility and volume-ratio calculations.
    """

    def __init__(
        self,
        dataframe: DataFrame,
        metadata: dict = None,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        rsi_period: int = 14,
        bb_period: int = 20,
        vol_window: int = 20,
    ):
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.rsi_period = rsi_period
        self.bb_period = bb_period
        self.vol_window = vol_window
        super().__init__(dataframe, metadata)

    # ------------------------------------------------------------------
    def process(self) -> DataFrame:
        """Compute all five risk features and return the enriched DataFrame."""
        df = self.dataframe

        # --- Feature 1: MACD histogram (normalized) ---
        # Divide by rolling std so scale is comparable across regimes.
        macd_out = ta.MACD(
            df,
            fastperiod=self.macd_fast,
            slowperiod=self.macd_slow,
            signalperiod=self.macd_signal,
        )
        hist = macd_out["macdhist"]
        roll_std = hist.rolling(self.vol_window).std()
        roll_std = roll_std.where(roll_std > 1e-10, other=np.nan)
        df["rf_macd_hist"] = (hist / roll_std).fillna(0.0).clip(-10.0, 10.0)

        # --- Feature 2: RSI scaled to [0, 1] ---
        rsi_raw = ta.RSI(df, timeperiod=self.rsi_period)
        df["rf_rsi"] = (rsi_raw / 100.0).fillna(0.5)

        # --- Feature 3: Annualised return volatility, z-scored ---
        log_ret = np.log(df["close"] / df["close"].shift(1))
        rolling_vol = log_ret.rolling(self.vol_window).std() * np.sqrt(252)
        vol_mean = rolling_vol.rolling(252).mean()
        vol_std = rolling_vol.rolling(252).std()
        vol_std = vol_std.where(vol_std > 1e-10, other=np.nan)
        df["rf_volatility"] = ((rolling_vol - vol_mean) / vol_std).fillna(0.0).clip(-10.0, 10.0)

        # --- Feature 4: Bollinger %B ---
        bb_out = ta.BBANDS(df, timeperiod=self.bb_period, nbdevup=2.0, nbdevdn=2.0)
        band_width = bb_out["upperband"] - bb_out["lowerband"]
        band_width = band_width.where(band_width > 1e-10, other=np.nan)
        df["rf_bb_pctb"] = (
            (df["close"] - bb_out["lowerband"]) / band_width
        ).fillna(0.5).clip(-1.0, 2.0)

        # --- Feature 5: Log volume ratio ---
        mean_vol = df["volume"].rolling(self.vol_window).mean()
        mean_vol = mean_vol.where(mean_vol > 1e-10, other=np.nan)
        df["rf_vol_ratio"] = np.log(df["volume"] / mean_vol).fillna(0.0).clip(-10.0, 10.0)

        return df