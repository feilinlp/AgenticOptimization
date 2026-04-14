"""AOF_Portfolio — Agentic Optimization Framework Portfolio Strategy.

Three-layer pipeline for risk-aware single-asset portfolio allocation:

  Layer 1 │ RiskFactorAlpha
  ─────────┼────────────────────────────────────────────────────────────
           │ Computes 5 risk-aware signals per bar from OHLCV data:
           │   rf_macd_hist, rf_rsi, rf_volatility, rf_bb_pctb, rf_vol_ratio

  Layer 2 │ AOFAgent (PPO)
  ─────────┼────────────────────────────────────────────────────────────
           │ A trained PPO agent maps a rolling window of Layer 1 features
           │ to a conviction scalar ∈ [-1, 1].
           │ Reward during training = step_return − λ × drawdown_penalty
           │ (Yu & Chang, 2026 inspiration)

  Layer 3 │ MinVar Solver
  ─────────┼────────────────────────────────────────────────────────────
           │ Single-asset mode: weight = (conviction + 1) / 2  ∈ [0, 1]
           │ Multi-asset mode : conviction scores are blended 50/50 with
           │   minimum-variance weights (Agarwal et al., 2006 inspiration).

Pre-requisites
--------------
Train the agent before running the backtest:

    python -m aof.train --pair AAPL/USD --timeframe 1d --timesteps 200000

Backtest command
----------------
    portbench backtesting \\
        --strategy AOF_Portfolio \\
        --strategy-path ./user_data/strategies \\
        --timeframe 1d \\
        --timerange 20230101-20260101 \\
        --pairs AAPL/USD \\
        --dry-run-wallet 100000

References
----------
- Yu & Chang (2026) — risk-aware reward design (Layer 2).
- Agarwal et al. (2006) — Online Newton Step / MinVar motivation (Layer 3).
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Freqtrade loads strategies from user_data/strategies/, which is two levels
# below the project root.  Inject the root so that `aof` and `alpha` packages
# resolve correctly regardless of how portbench is invoked.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy
from pandas import DataFrame

from alpha.RiskFactorAlpha import FEATURE_COLS, RiskFactorAlpha
from aof.agent import AOFAgent, DEFAULT_MODEL_PATH

logger = logging.getLogger(__name__)

# Observation window — must match the value used during training.
WINDOW_SIZE = 20

# Minimum weight below which we treat a position as closed.
_WEIGHT_THRESHOLD = 0.05


class AOF_Portfolio(IStrategy):
    """
    Agentic Optimization Framework — Single-Asset Baseline Portfolio Strategy.

    The strategy is intentionally weight-driven (like ONS / MinVar) and does
    *not* rely on traditional entry/exit signals.  Instead, the RL agent's
    conviction directly controls the fraction of capital allocated to each pair.
    """

    INTERFACE_VERSION = 3
    timeframe = "1d"
    stoploss = -1.0
    position_adjustment_enable = True
    max_entry_position_adjustment = -1
    process_only_new_candles = True
    # Extra candles needed for the Layer 1 rolling indicators to warm up
    startup_candle_count = WINDOW_SIZE + 30

    minimal_roi = {}

    # ------------------------------------------------------------------
    # Agent lifecycle (class-level singleton — shared across all pairs)
    # ------------------------------------------------------------------
    _agent: Optional[AOFAgent] = None
    _agent_loaded: bool = False

    @classmethod
    def _get_agent(cls) -> AOFAgent:
        """Load and cache the trained PPO agent on first call."""
        if not cls._agent_loaded:
            agent = AOFAgent()
            model_zip = Path(str(DEFAULT_MODEL_PATH) + ".zip")
            if model_zip.exists():
                try:
                    agent.load()
                    logger.info("AOF agent loaded successfully.")
                except Exception as exc:
                    logger.error(f"Failed to load AOF agent: {exc}")
            else:
                logger.warning(
                    f"AOF model not found at {model_zip}. "
                    "Using neutral (0.5) allocation until training is run. "
                    "Run: python -m aof.train"
                )
            cls._agent = agent
            cls._agent_loaded = True
        return cls._agent

    # ------------------------------------------------------------------
    # Layer 1 + 2: build per-bar conviction scores
    # ------------------------------------------------------------------

    @staticmethod
    def _build_observation(df: pd.DataFrame, idx: int) -> np.ndarray:
        """Return the flattened feature window ending at bar ``idx``."""
        end = idx + 1
        start = max(0, end - WINDOW_SIZE)
        window = df[FEATURE_COLS].iloc[start:end].values.astype(np.float32)
        if len(window) < WINDOW_SIZE:
            pad = np.zeros(
                (WINDOW_SIZE - len(window), len(FEATURE_COLS)), dtype=np.float32
            )
            window = np.vstack([pad, window])
        return window.flatten()

    @staticmethod
    def _compute_convictions(df: pd.DataFrame, agent: AOFAgent) -> np.ndarray:
        """Run the agent over all bars and return conviction array."""
        n = len(df)
        convictions = np.zeros(n, dtype=np.float32)
        for i in range(WINDOW_SIZE, n):
            obs = AOF_Portfolio._build_observation(df, i)
            convictions[i] = agent.predict(obs)
        return convictions

    # ------------------------------------------------------------------
    # Layer 3: MinVar solver (single-asset and multi-asset)
    # ------------------------------------------------------------------

    @staticmethod
    def _conviction_to_weight(conviction: float) -> float:
        """Map a scalar conviction ∈ [-1, 1] to a weight ∈ [0, 1]."""
        return float(np.clip((conviction + 1.0) / 2.0, 0.0, 1.0))

    @staticmethod
    def _minvar_blend(
        conviction_weights: dict,
        price_data: pd.DataFrame,
        lookback: int = 30,
        agent_alpha: float = 0.5,
    ) -> dict:
        """Blend agent conviction weights with minimum-variance weights.

        For single-asset mode this just clamps and returns the raw weight.
        For multi-asset mode it blends:
            final = agent_alpha × conviction_w + (1 − agent_alpha) × minvar_w

        This is the simplified Layer 3 solver inspired by Agarwal et al. (2006).

        Parameters
        ----------
        conviction_weights : dict
            {pair → weight ∈ [0, 1]} from the RL agent.
        price_data : pd.DataFrame
            Aligned close-price DataFrame (index=date, columns=pairs).
        lookback : int
            Look-back window (bars) for the covariance matrix.
        agent_alpha : float
            Blending factor for the agent's weights (0 = pure MinVar, 1 = pure agent).
        """
        pairs = list(conviction_weights.keys())

        if len(pairs) == 1:
            pair = pairs[0]
            return {pair: float(np.clip(conviction_weights[pair], 0.0, 1.0))}

        # Conviction weights → normalised to sum = 1 over invested pairs
        raw_w = np.array([conviction_weights[p] for p in pairs], dtype=float)
        raw_w = np.clip(raw_w, 0.0, 1.0)
        total = raw_w.sum()
        raw_w = raw_w / total if total > 1e-8 else np.ones(len(pairs)) / len(pairs)

        # Minimum-variance weights (Agarwal et al. 2006 / standard MVP)
        try:
            recent_prices = price_data[pairs].dropna().tail(lookback)
            if len(recent_prices) < 5:
                raise ValueError("Insufficient price history for MinVar")
            returns = recent_prices.pct_change().dropna()
            cov = returns.cov().values
            inv_cov = np.linalg.pinv(cov)
            ones = np.ones(len(pairs))
            mv_w = inv_cov @ ones / max(ones @ inv_cov @ ones, 1e-12)
            mv_w = np.maximum(mv_w, 0.0)
            mv_total = mv_w.sum()
            mv_w = mv_w / mv_total if mv_total > 1e-8 else np.ones(len(pairs)) / len(pairs)
        except Exception as exc:
            logger.debug(f"MinVar computation failed ({exc}), using equal weights.")
            mv_w = np.ones(len(pairs)) / len(pairs)

        # Blend
        blended = agent_alpha * raw_w + (1.0 - agent_alpha) * mv_w
        blended = blended / max(blended.sum(), 1e-10)

        return {pair: float(blended[i]) for i, pair in enumerate(pairs)}

    # ------------------------------------------------------------------
    # Freqtrade IStrategy hooks
    # ------------------------------------------------------------------

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        current_pair = metadata["pair"]
        agent = self._get_agent()

        # ── Layer 1: compute risk features ────────────────────────────
        dataframe = RiskFactorAlpha(dataframe, metadata).process()

        # ── Layer 2: per-bar agent conviction ─────────────────────────
        convictions = self._compute_convictions(dataframe, agent)
        dataframe["aof_conviction"] = convictions

        # ── Layer 3: conviction → target_weight ───────────────────────
        if self.dp:
            # current_whitelist() requires a live pairlist provider.
            # It raises OperationalException when the UI fetches a single
            # pair's chart history (FreqUI chart view, RunMode.OTHER).
            # Fall back to the single pair from metadata in that case.
            try:
                whitelist = self.dp.current_whitelist()
            except Exception:
                logger.debug(
                    "Pairlist provider unavailable "
                    f"(UI/chart mode) — using single pair: {current_pair}"
                )
                whitelist = [current_pair]

            if len(whitelist) > 1:
                # Multi-asset: evaluate agent on latest bar for every pair,
                # then blend with MinVar weights.
                conviction_last: dict = {}
                price_dict: dict = {}

                for pair in whitelist:
                    pair_df = self.dp.get_pair_dataframe(pair, self.timeframe)
                    if pair_df.empty:
                        conviction_last[pair] = 0.5
                        price_dict[pair] = pd.Series(dtype=float)
                        continue

                    pair_df_enriched = RiskFactorAlpha(pair_df).process()
                    obs = self._build_observation(
                        pair_df_enriched, len(pair_df_enriched) - 1
                    )
                    raw = agent.predict(obs)
                    conviction_last[pair] = self._conviction_to_weight(raw)
                    price_dict[pair] = pair_df["close"]

                aligned_prices = pd.DataFrame(price_dict).dropna()
                final_weights = self._minvar_blend(conviction_last, aligned_prices)
                dataframe["target_weight"] = final_weights.get(current_pair, 0.0)

            else:
                # Single-asset baseline: direct linear mapping
                dataframe["target_weight"] = (
                    (dataframe["aof_conviction"] + 1.0) / 2.0
                ).clip(0.0, 1.0)

        else:
            # No data-provider (e.g. unit tests): direct mapping
            dataframe["target_weight"] = (
                (dataframe["aof_conviction"] + 1.0) / 2.0
            ).clip(0.0, 1.0)

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, "enter_long"] = (
            dataframe["target_weight"] > _WEIGHT_THRESHOLD
        ).astype(int)
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, "exit_long"] = (
            dataframe["target_weight"] <= _WEIGHT_THRESHOLD
        ).astype(int)
        return dataframe

    # ------------------------------------------------------------------
    # Position sizing (same pattern as ONS / MinVar)
    # ------------------------------------------------------------------

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return proposed_stake

        target_weight = float(dataframe.iloc[-1].get("target_weight", 0.0))
        if not np.isfinite(target_weight) or target_weight <= 0:
            return proposed_stake

        total_wallet = self._get_total_wallet(pair, current_time, current_rate)
        return total_wallet * target_weight

    def adjust_trade_position(
        self,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        min_stake: float,
        max_stake: float,
        **kwargs,
    ) -> Optional[float]:
        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if dataframe.empty:
            return None

        target_weight = float(dataframe.iloc[-1].get("target_weight", 0.0))
        if not np.isfinite(target_weight) or target_weight <= 0:
            return None

        total_wallet = self._get_total_wallet(trade.pair, current_time, current_rate)
        target_size = target_weight * total_wallet
        current_value = trade.amount * current_rate
        diff = target_size - current_value

        # Only rebalance if the drift exceeds 2 % of total wallet
        if total_wallet > 0 and abs(diff) / total_wallet > 0.02:
            if diff < 0:
                diff = max(diff, -trade.stake_amount)
            if abs(diff) >= (min_stake or 0):
                return float(diff)

        return None

    # ------------------------------------------------------------------
    # Wallet helper (shared across strategies)
    # ------------------------------------------------------------------

    def _get_total_wallet(
        self, pair: str, current_time: datetime, current_rate: float
    ) -> float:
        if self.wallets:
            total = self.wallets.get_free(self.config["stake_currency"])
            for t in Trade.get_open_trades():
                if t.pair == pair:
                    total += t.amount * current_rate
                else:
                    try:
                        pair_df, _ = self.dp.get_analyzed_dataframe(t.pair, self.timeframe)
                        rate = pair_df.loc[
                            pair_df["date"] == current_time, "close"
                        ].values[0]
                        total += t.amount * rate
                    except (IndexError, KeyError):
                        total += t.stake_amount
        else:
            total = float(self.config.get("dry_run_wallet", 100_000))
        return total
