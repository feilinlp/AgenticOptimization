"""AOF Layer 2 — RL Portfolio Environment.

A single-asset gymnasium environment that drives the PPO agent training.

State
-----
A flattened array of shape (window_size × n_features,) containing the last
``window_size`` bars of the five Layer 1 risk features:
  [rf_macd_hist, rf_rsi, rf_volatility, rf_bb_pctb, rf_vol_ratio]

Action
------
A continuous scalar ∈ [-1, 1]:
  -1  →  fully flat  (weight = 0)
   0  →  half-invested (weight = 0.5)
  +1  →  fully invested (weight = 1)

The action is mapped to a long-only position weight via:
  weight = (action + 1) / 2

Reward
------
Inspired by Yu & Chang (2026):
  reward_t = step_return_t − λ_dd × drawdown_t

  where drawdown_t = (peak_portfolio_value − current_value) / peak_value

The drawdown penalty encourages the agent to protect capital and reduce
maximum drawdown, not just maximise raw returns.

References
----------
Yu & Chang (2026) — "A hierarchical signal-to-policy learning framework for
risk-aware portfolio optimization."
"""

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        _GYM_AVAILABLE = True
    except ImportError:
        _GYM_AVAILABLE = False
        gym = None  # type: ignore[assignment]
        spaces = None  # type: ignore[assignment]

from alpha.RiskFactorAlpha import FEATURE_COLS


def _require_gym():
    if not _GYM_AVAILABLE:
        raise ImportError(
            "gymnasium (or gym) is required for the RL environment.\n"
            "Install with: pip install 'gymnasium==1.2.3' 'stable_baselines3==2.7.1'"
        )


# Use object as base when gym is unavailable so the file can still be imported
_GymBase = gym.Env if _GYM_AVAILABLE else object


class RLPortfolioEnv(_GymBase):
    """Single-asset risk-aware RL environment for the AOF baseline.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing OHLCV columns *plus* the five Layer 1 feature
        columns produced by ``RiskFactorAlpha.process()``.  Must have no NaN
        rows in FEATURE_COLS (call ``df.dropna()`` before passing).
    window_size : int
        Number of past bars in each observation vector.
    lambda_dd : float
        Drawdown penalty coefficient λ in the reward function.
        0.0 = pure return maximisation; higher values → more risk-aversion.
    initial_capital : float
        Starting portfolio value used for drawdown tracking.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int = 20,
        lambda_dd: float = 0.5,
        initial_capital: float = 10_000.0,
    ):
        _require_gym()
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.window_size = window_size
        self.lambda_dd = lambda_dd
        self.initial_capital = initial_capital
        self.n_features = len(FEATURE_COLS)

        # Observation: flattened window of risk features
        obs_dim = window_size * self.n_features
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
        )

        # Action: single continuous value in [-1, 1]
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self._n_bars = len(self.df)
        # Internal state (reset on each episode)
        self._step_idx: int = 0
        self._portfolio_value: float = initial_capital
        self._peak_value: float = initial_capital

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Start after the first complete window so we always have a full obs
        self._step_idx = self.window_size
        self._portfolio_value = self.initial_capital
        self._peak_value = self.initial_capital
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        action_scalar = float(np.clip(action[0], -1.0, 1.0))

        # Map [-1, 1] → long-only weight [0, 1]
        weight = (action_scalar + 1.0) / 2.0

        # One-step price return
        prev_close = float(self.df["close"].iloc[self._step_idx - 1])
        curr_close = float(self.df["close"].iloc[self._step_idx])
        price_return = (curr_close - prev_close) / max(prev_close, 1e-10)

        # Portfolio return for this bar
        step_return = weight * price_return
        self._portfolio_value *= 1.0 + step_return

        # Running peak (for drawdown)
        self._peak_value = max(self._peak_value, self._portfolio_value)
        drawdown = (self._peak_value - self._portfolio_value) / max(self._peak_value, 1e-10)

        # Risk-aware reward (Yu & Chang 2026)
        reward = float(step_return - self.lambda_dd * drawdown)

        self._step_idx += 1
        terminated = self._step_idx >= self._n_bars - 1
        truncated = False

        info = {
            "portfolio_value": self._portfolio_value,
            "drawdown": drawdown,
            "weight": weight,
            "step_return": step_return,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        dd = (self._peak_value - self._portfolio_value) / max(self._peak_value, 1e-10)
        print(
            f"Step {self._step_idx:5d} | "
            f"Portfolio: ${self._portfolio_value:,.2f} | "
            f"Drawdown: {dd:.2%}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Return the flattened observation window ending at the current step."""
        end = self._step_idx + 1
        start = max(0, end - self.window_size)
        window = self.df[FEATURE_COLS].iloc[start:end].values.astype(np.float32)

        if len(window) < self.window_size:
            # Pad the beginning with zeros for the first few bars
            pad = np.zeros(
                (self.window_size - len(window), self.n_features), dtype=np.float32
            )
            window = np.vstack([pad, window])

        return window.flatten()
