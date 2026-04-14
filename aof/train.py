"""AOF Training Entry-Point.

Trains the Layer 2 PPO agent on a single asset's historical OHLCV data and
saves the model to ``aof/models/aof_agent.zip``.

Usage
-----
    # Default: train on AAPL/USD 1d for 200 000 timesteps
    python -m aof.train

    # Custom pair, timeframe, and training budget
    python -m aof.train --pair NVDA/USD --timeframe 1d --timesteps 500000

    # Adjust risk-penalty and observation window
    python -m aof.train --lambda-dd 0.8 --window 30

Pipeline
--------
1. Load OHLCV feather file from ``user_data/data/usstock/``.
2. Apply RiskFactorAlpha (Layer 1) → 5 risk features per bar.
3. Drop NaN rows (warm-up bars from rolling indicators).
4. Split into train / validation sets (80 / 20 chronological split).
5. Create RLPortfolioEnv on the training set.
6. Train PPO agent for ``--timesteps`` environment steps.
7. Save model to ``aof/models/aof_agent.zip``.
8. Run a quick evaluation loop on the validation set and print metrics.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.RiskFactorAlpha import RiskFactorAlpha
from aof.agent import AOFAgent
from aof.environment import RLPortfolioEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "user_data" / "data" / "portfoliobench"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ohlcv(pair: str, timeframe: str) -> pd.DataFrame:
    """Load OHLCV data from a feather file.

    Parameters
    ----------
    pair : str
        Pair name in freqtrade format, e.g. ``"AAPL/USD"`` or ``"NVDA/USD"``.
    timeframe : str
        Timeframe string, e.g. ``"1d"`` or ``"4h"``.

    Returns
    -------
    pd.DataFrame
        Sorted OHLCV DataFrame with a ``date`` column.
    """
    # freqtrade feather naming: AAPL_USD-1d.feather
    ticker = pair.replace("/", "_")
    file_path = DATA_DIR / f"{ticker}-{timeframe}.feather"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}\n"
            f"Available files in {DATA_DIR}:\n"
            + "\n".join(f"  {p.name}" for p in sorted(DATA_DIR.glob("*.feather"))[:10])
        )
    df = pd.read_feather(file_path)
    df = df.sort_values("date").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} bars for {pair} [{timeframe}]")
    return df


# ---------------------------------------------------------------------------
# Quick evaluation helper
# ---------------------------------------------------------------------------

def evaluate_agent(agent: AOFAgent, df: pd.DataFrame, window_size: int,
                   lambda_dd: float) -> dict:
    """Run the agent deterministically on ``df`` and return performance metrics."""
    env = RLPortfolioEnv(df, window_size=window_size, lambda_dd=lambda_dd)
    obs, _ = env.reset()
    done = False
    portfolio_values = [env.initial_capital]
    weights = []

    while not done:
        action_scalar = agent.predict(obs)
        action = np.array([action_scalar], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        portfolio_values.append(info["portfolio_value"])
        weights.append(info["weight"])

    portfolio_values = np.array(portfolio_values)
    returns = np.diff(portfolio_values) / portfolio_values[:-1]

    total_return = (portfolio_values[-1] / portfolio_values[0]) - 1.0
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (peak - portfolio_values) / np.maximum(peak, 1e-10)
    max_dd = float(drawdowns.max())

    sharpe = 0.0
    if len(returns) > 1 and returns.std() > 1e-10:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(252))

    return {
        "total_return_pct": round(total_return * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "annualised_sharpe": round(sharpe, 3),
        "mean_weight": round(float(np.mean(weights)), 3),
        "n_bars": len(returns),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AOF Layer 2 PPO agent on a single US stock."
    )
    parser.add_argument(
        "--pair", default="AAPL/USD",
        help="Asset pair in freqtrade format (default: AAPL/USD)"
    )
    parser.add_argument(
        "--timeframe", default="1d",
        help="OHLCV timeframe (default: 1d)"
    )
    parser.add_argument(
        "--timesteps", type=int, default=200_000,
        help="Total PPO training timesteps (default: 200000)"
    )
    parser.add_argument(
        "--window", type=int, default=20,
        help="Observation window size in bars (default: 20)"
    )
    parser.add_argument(
        "--lambda-dd", type=float, default=0.5,
        help="Drawdown penalty coefficient λ in reward function (default: 0.5)"
    )
    parser.add_argument(
        "--train-split", type=float, default=0.8,
        help="Fraction of data used for training (default: 0.8)"
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Override model save path (default: aof/models/aof_agent)"
    )
    args = parser.parse_args()

    # ── 1. Load and enrich data ────────────────────────────────────────
    logger.info(f"Loading {args.pair} [{args.timeframe}] …")
    df_raw = load_ohlcv(args.pair, args.timeframe)

    logger.info("Applying RiskFactorAlpha (Layer 1) …")
    df = RiskFactorAlpha(df_raw).process()
    df = df.dropna().reset_index(drop=True)
    logger.info(f"{len(df)} usable bars after dropping NaN warm-up rows")

    if len(df) < args.window * 2:
        raise ValueError(
            f"Not enough data ({len(df)} bars) for window_size={args.window}. "
            "Download more history or reduce --window."
        )

    # ── 2. Train / validation split ───────────────────────────────────
    split_idx = int(len(df) * args.train_split)
    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_val = df.iloc[split_idx:].reset_index(drop=True)
    logger.info(
        f"Train: {len(df_train)} bars | Validation: {len(df_val)} bars  "
        f"(split at index {split_idx})"
    )

    # ── 3. Create environment and agent ───────────────────────────────
    env = RLPortfolioEnv(df_train, window_size=args.window, lambda_dd=args.lambda_dd)

    model_path = Path(args.model_path) if args.model_path else None
    agent = AOFAgent(env=env, model_path=model_path) if model_path else AOFAgent(env=env)

    # ── 4. Train ──────────────────────────────────────────────────────
    agent.train(total_timesteps=args.timesteps)

    # ── 5. Evaluate on validation set ─────────────────────────────────
    if len(df_val) > args.window + 5:
        logger.info("Evaluating on validation set …")
        metrics = evaluate_agent(agent, df_val, args.window, args.lambda_dd)
        logger.info("Validation metrics:")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")
    else:
        logger.warning("Validation set too small for meaningful evaluation.")

    logger.info("Done. Run the AOF_Portfolio strategy with:")
    logger.info(
        "  portbench backtesting "
        "--strategy AOF_Portfolio "
        "--strategy-path ./user_data/strategies "
        "--timeframe 1d "
        "--pairs AAPL/USD"
    )


if __name__ == "__main__":
    main()
