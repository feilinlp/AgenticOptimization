"""AOF local integration test.

Tests all three layers end-to-end using *synthetic* OHLCV data so that no
feather files or trained model are needed.  Designed to run in under 30
seconds.

Usage
-----
    python scripts/test_aof_local.py

What it tests
-------------
  [L1] RiskFactorAlpha produces the expected 5 feature columns with no NaN.
  [L2] RLPortfolioEnv steps through a full episode without error (skipped if
       gymnasium is not installed).
  [L2] AOFAgent.predict() returns 0.0 (neutral) when no model is loaded.
  [L3] AOF_Portfolio._minvar_blend() handles single- and multi-asset inputs.
  [PIPE] PortfolioPipeline with PortfolioAlgorithm.AOF runs Stages 1-5 on
       synthetic data written to a temp directory.

Exit codes
----------
  0 — all tests passed
  1 — one or more tests failed
"""

import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
SKIP = "\033[33mSKIP\033[0m"

results: list[tuple[str, str, str]] = []  # (test_name, status, note)


def check(name: str, fn):
    """Run fn(), record PASS / FAIL / SKIP."""
    try:
        note = fn() or ""
        results.append((name, PASS, str(note)))
    except ImportError as exc:
        results.append((name, SKIP, f"missing dep: {exc}"))
    except Exception:
        results.append((name, FAIL, traceback.format_exc().splitlines()[-1]))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Return a synthetic OHLCV DataFrame with realistic price dynamics."""
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0.0005, 0.015, n)
    close = 150.0 * np.exp(np.cumsum(log_ret))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    volume = rng.uniform(1e6, 5e6, n)
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


# ---------------------------------------------------------------------------
# Layer 1 tests
# ---------------------------------------------------------------------------

def test_l1_feature_columns():
    from alpha.RiskFactorAlpha import RiskFactorAlpha, FEATURE_COLS
    df = make_ohlcv(300)
    out = RiskFactorAlpha(df.copy()).process()
    missing = [c for c in FEATURE_COLS if c not in out.columns]
    assert not missing, f"Missing columns: {missing}"
    df_clean = out.dropna(subset=FEATURE_COLS)
    assert len(df_clean) > 200, f"Too many NaN rows: {len(out) - len(df_clean)}"
    return f"{len(FEATURE_COLS)} features, {len(df_clean)} clean rows"


def test_l1_feature_ranges():
    from alpha.RiskFactorAlpha import RiskFactorAlpha, FEATURE_COLS
    df = make_ohlcv(300)
    out = RiskFactorAlpha(df.copy()).process().dropna(subset=FEATURE_COLS)

    rsi = out["rf_rsi"]
    assert rsi.between(0.0, 1.0).all(), "rf_rsi out of [0,1]"

    for col in ["rf_macd_hist", "rf_volatility", "rf_vol_ratio"]:
        assert out[col].between(-10.0, 10.0).all(), f"{col} exceeds clip bounds"
    return "all features within expected bounds"


# ---------------------------------------------------------------------------
# Layer 2 tests
# ---------------------------------------------------------------------------

def test_l2_env_episode():
    from alpha.RiskFactorAlpha import RiskFactorAlpha
    from aof.environment import RLPortfolioEnv  # raises ImportError if no gym

    df = make_ohlcv(300)
    df = RiskFactorAlpha(df.copy()).process().dropna().reset_index(drop=True)
    env = RLPortfolioEnv(df, window_size=20, lambda_dd=0.5)

    obs, _ = env.reset()
    assert obs.shape == (20 * 5,), f"Bad obs shape: {obs.shape}"

    total_reward = 0.0
    steps = 0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        done = terminated or truncated
        assert "portfolio_value" in info

    assert steps > 0
    return f"{steps} steps, total_reward={total_reward:.4f}"


def test_l2_agent_neutral_predict():
    from aof.agent import AOFAgent
    import numpy as np

    agent = AOFAgent()  # no model loaded
    obs = np.zeros(20 * 5, dtype=np.float32)
    result = agent.predict(obs)
    assert result == 0.0, f"Expected 0.0 neutral, got {result}"
    assert not agent.is_loaded
    return "returns 0.0 neutral when untrained"


# ---------------------------------------------------------------------------
# Layer 3 tests
# ---------------------------------------------------------------------------

def test_l3_minvar_single_asset():
    sys.path.insert(0, str(PROJECT_ROOT / "user_data" / "strategies"))
    from AOF_Portfolio import AOF_Portfolio

    weights = AOF_Portfolio._minvar_blend(
        {"AAPL/USD": 0.8},
        pd.DataFrame({"AAPL/USD": [100.0, 101.0, 102.0]}),
    )
    assert "AAPL/USD" in weights
    assert 0.0 <= weights["AAPL/USD"] <= 1.0
    return f"single-asset weight={weights['AAPL/USD']:.3f}"


def test_l3_minvar_multi_asset():
    sys.path.insert(0, str(PROJECT_ROOT / "user_data" / "strategies"))
    from AOF_Portfolio import AOF_Portfolio

    rng = np.random.default_rng(0)
    prices = pd.DataFrame({
        "AAPL/USD": 150.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))),
        "NVDA/USD": 600.0 * np.exp(np.cumsum(rng.normal(0, 0.015, 60))),
        "GOOGL/USD": 170.0 * np.exp(np.cumsum(rng.normal(0, 0.012, 60))),
    })
    conviction = {"AAPL/USD": 0.7, "NVDA/USD": 0.4, "GOOGL/USD": 0.6}
    weights = AOF_Portfolio._minvar_blend(conviction, prices)

    assert set(weights.keys()) == {"AAPL/USD", "NVDA/USD", "GOOGL/USD"}
    total = sum(weights.values())
    assert abs(total - 1.0) < 1e-6, f"Weights don't sum to 1: {total}"
    return f"weights sum={total:.6f}, {weights}"


# ---------------------------------------------------------------------------
# Full pipeline integration test
# ---------------------------------------------------------------------------

def test_pipeline_aof():
    """Run the full PortfolioPipeline with AOF algorithm on synthetic data."""
    from pipeline.config import PresetConfigs
    from pipeline.orchestrator import PortfolioPipeline
    from alpha.RiskFactorAlpha import FEATURE_COLS

    df = make_ohlcv(300)

    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "usstock"
        data_dir.mkdir()
        feather_path = data_dir / "AAPL_USD-1d.feather"
        df.to_feather(feather_path)

        cfg = PresetConfigs.aof_single_asset(
            pairs=["AAPL/USD"],
            timerange="20220101-20230101",
        )
        cfg.data.data_dir = str(data_dir)
        cfg.output_dir = str(Path(tmpdir) / "output")
        cfg.enable_validation = False
        cfg.validate_alpha_signals = False
        cfg.validate_strategy_signals = False
        cfg.validate_portfolio_weights = False

        pipeline = PortfolioPipeline(cfg)
        result = pipeline.run()

        assert result.portfolio_weights is not None, "No weights produced"
        assert result.metrics is not None, "No metrics produced"

        metrics = result.metrics
        return (
            f"total_return={metrics['total_return_pct']:.2f}% | "
            f"sharpe={metrics['annualised_sharpe']:.3f} | "
            f"max_dd={metrics['max_drawdown_pct']:.2f}%"
        )


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  AOF Local Integration Tests")
    print("=" * 65 + "\n")

    check("[L1] Feature columns produced",        test_l1_feature_columns)
    check("[L1] Feature value ranges",            test_l1_feature_ranges)
    check("[L2] Env full episode",                test_l2_env_episode)
    check("[L2] Agent neutral predict",           test_l2_agent_neutral_predict)
    check("[L3] MinVar single-asset",             test_l3_minvar_single_asset)
    check("[L3] MinVar multi-asset blend",        test_l3_minvar_multi_asset)
    check("[PIPE] Full AOF pipeline",             test_pipeline_aof)

    print(f"{'Test':<40} {'Status':<10} Notes")
    print("-" * 65)
    failed = 0
    for name, status, note in results:
        print(f"{name:<40} {status:<18} {note[:60]}")
        if "FAIL" in status:
            failed += 1

    print()
    if failed:
        print(f"  {failed} test(s) FAILED.\n")
        sys.exit(1)
    else:
        print("  All tests passed (SKIP = optional dependency not installed).\n")
        sys.exit(0)
