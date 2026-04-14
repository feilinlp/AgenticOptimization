# AOF Phase 2.1 — Architecture Breakdown

A reference document covering every file created or modified during the Phase 2.1
implementation session. Written before the first commit to the fork.

---

## 1. File Inventory

### New files

| File | Purpose |
|------|---------|
| `alpha/RiskFactorAlpha.py` | Layer 1 — five-feature risk-aware alpha bundle |
| `aof/__init__.py` | Makes `aof/` a Python package |
| `aof/environment.py` | Layer 2 — `gymnasium.Env` RL environment |
| `aof/agent.py` | Layer 2 — PPO agent wrapper (train + predict) |
| `aof/train.py` | Layer 2 — standalone training entry-point script |
| `user_data/strategies/AOF_Portfolio.py` | Layer 3 — Freqtrade `IStrategy` that chains all three layers |
| `scripts/test_aof_local.py` | End-to-end integration test using synthetic data |
| `docker-compose.override.yml` | Local Docker override — mounts `aof/` and `alpha/` into the container |
| `user_data/requirements.txt` | AOF-specific Python dependencies baked into the Docker image |

### Modified files

| File | What changed |
|------|-------------|
| `pipeline/config.py` | Added `AlphaType.RISK_FACTOR`, `PortfolioAlgorithm.AOF`, and `PresetConfigs.aof_single_asset()` preset |
| `pipeline/orchestrator.py` | Wired `RISK_FACTOR` alpha into `_stage_generate_alpha()`; added `AOF` branch and `_compute_aof_weights()` method to `_stage_construct_portfolio()` |
| `freqtrade/freqtrade/commands/arguments.py` | Python 3.13 argparse fix — `_build_args()` now skips `dest=` for positional arguments |
| `Dockerfile` | Added `COPY user_data/requirements.txt` + `pip install` step for AOF dependencies |
| `.gitignore` | Added explicit `docker-compose.override.yml` entry |

---

## 2. The 3-Layer Pipeline Explained

### Layer 1 — Signal Extraction (`alpha/RiskFactorAlpha.py`)

**What it does:** Takes a raw OHLCV DataFrame and enriches it with five
normalised, risk-aware numerical features. These features form the "state
vocabulary" that the RL agent reads.

**Where it lives:** `alpha/RiskFactorAlpha.py`, implementing the existing
`IAlpha` interface (`alpha/interface.py`). It can be used standalone or
registered in the pipeline via `AlphaType.RISK_FACTOR`.

**The five features:**

| Column | Raw indicator | Normalisation | Risk dimension captured |
|--------|--------------|---------------|------------------------|
| `rf_macd_hist` | MACD histogram (fast=12, slow=26, signal=9) | Divided by its own 20-bar rolling standard deviation | Momentum direction and strength |
| `rf_rsi` | Wilder RSI (period=14) | Divided by 100 → maps to `[0, 1]` | Mean-reversion pressure (overbought / oversold) |
| `rf_volatility` | 20-bar log-return standard deviation, annualised | Z-scored over a 252-bar rolling window | Current volatility regime |
| `rf_bb_pctb` | Bollinger %B (period=20, 2σ bands) | Already in `[0, 1]` by construction | Price position relative to statistical range |
| `rf_vol_ratio` | `log(volume / 20-bar mean volume)` | Log-transform keeps scale symmetric around 0 | Unusual liquidity / activity shifts |

All five columns are hard-clipped to `[-10, 10]` before being passed to the
agent, preventing rare extreme events from dominating neural-network inputs.

---

### Layer 2 — Agentic Learning (`aof/environment.py`, `aof/agent.py`, `aof/train.py`)

#### The gymnasium Environment (`aof/environment.py`)

**Observation space (state):**
A flat `float32` array of shape `(window_size × 5,)` — by default `(20 × 5,) = (100,)`.
At each time step the environment assembles a sliding window of the last 20 bars of
Layer 1 features, flattens it, and presents it to the agent. Bars before the first
full window are zero-padded. The observation bounds are `[-10, 10]` per element,
matching the clip range applied in `RiskFactorAlpha`.

**Action space:**
A single continuous scalar in `[-1, 1]` (`gymnasium.spaces.Box` of shape `(1,)`).
The sign and magnitude jointly encode the agent's conviction:

```
action = -1  →  fully flat      (position weight = 0.0)
action =  0  →  half-invested   (position weight = 0.5)
action = +1  →  fully invested  (position weight = 1.0)
```

The mapping is the affine transform `weight = (action + 1) / 2`, constraining
the strategy to long-only positions for this baseline.

**Reward function (risk-aware design):**

```
reward_t = step_return_t  −  λ × drawdown_t
```

Where:
- `step_return_t = weight_t × (close_t − close_{t-1}) / close_{t-1}` — the
  one-bar portfolio return earned by holding `weight_t` of the asset.
- `drawdown_t = (peak_portfolio_value − current_portfolio_value) / peak_portfolio_value` —
  the current drawdown from the running peak, computed on the simulated portfolio
  value that accumulates across the episode.
- `λ` (default `0.5`) — the drawdown penalty coefficient, a hyperparameter set
  via `--lambda-dd` in `aof/train.py`.

**Alignment with the risk-aware research goal:**
This reward design is directly inspired by Yu & Chang (2026), *"A hierarchical
signal-to-policy learning framework for risk-aware portfolio optimization."*
By subtracting a term proportional to the current drawdown, the agent is
penalised every time the portfolio sits below its historical high-water mark —
not just when a single step is negative. This trains the agent to avoid
prolonged underwater periods, not merely to maximise raw returns. A pure
Sharpe-maximisation agent would be indifferent to the path of returns as long
as the terminal value is high; this agent actively learns to protect capital.

#### The PPO Agent Wrapper (`aof/agent.py`)

`AOFAgent` is a thin wrapper around `stable_baselines3.PPO` with an
`MlpPolicy` (a multi-layer perceptron that maps the flat observation vector
to a Gaussian action distribution). Key training hyperparameters:

| Hyperparameter | Value | Rationale |
|---------------|-------|-----------|
| `learning_rate` | `3e-4` | Standard Adam LR for financial time-series |
| `n_steps` | `2048` | One rollout buffer before each gradient update |
| `batch_size` | `64` | Mini-batch size for PPO surrogate loss |
| `n_epochs` | `10` | Gradient updates per rollout |
| `gamma` | `0.99` | High discount — daily data, multi-year horizon |
| `ent_coef` | `0.01` | Mild entropy bonus to prevent premature policy collapse |
| `clip_range` | `0.2` | Standard PPO trust-region clip |

The trained model is serialised to `aof/models/aof_agent.zip` by `agent.train()`
and loaded back by `agent.load()`. When no model file exists, `agent.predict()`
returns `0.0` (neutral), so the strategy degrades gracefully to a 50 % constant
allocation rather than crashing.

#### Training Script (`aof/train.py`)

Running `python -m aof.train` performs the full supervised training loop:
1. Loads a feather file from `user_data/data/usstock/`.
2. Applies `RiskFactorAlpha` and drops NaN warm-up rows.
3. Splits 80 % / 20 % chronologically (no shuffle — time-series discipline).
4. Creates `RLPortfolioEnv` on the training split.
5. Trains PPO for `--timesteps` environment steps (default 200 000).
6. Evaluates deterministically on the validation split, printing total return,
   max drawdown, and annualised Sharpe.
7. Saves the model to `aof/models/aof_agent.zip`.

---

### Layer 3 — Classical Execution (`user_data/strategies/AOF_Portfolio.py`)

**Role:** Layer 3 is the bridge between the agent's raw signal and a valid
portfolio allocation. It lives inside a Freqtrade `IStrategy` so it plugs
directly into the existing backtesting and live-trading infrastructure.

#### Single-asset mode (baseline)

When only one pair is in the whitelist the mapping is a direct affine transform:

```
target_weight = clip((aof_conviction + 1) / 2,  0, 1)
```

The agent's conviction `∈ [-1, 1]` maps linearly to a portfolio weight
`∈ [0, 1]`. The result is stored in `dataframe["target_weight"]` at every bar.
This is the canonical baseline described in Phase 2.1.

#### Multi-asset mode (extensible)

When the whitelist contains N > 1 pairs, the strategy collects the conviction
score for each pair's latest bar, then applies a **MinVar blend** inspired by
Agarwal et al. (2006), *"Algorithms for portfolio management based on the
Newton method"*:

```
final_weight = 0.5 × conviction_weight  +  0.5 × minvar_weight
```

Where `conviction_weight` is the normalised vector of per-pair `(conviction+1)/2`
values, and `minvar_weight` is the standard minimum-variance solution:

```
w_mv = Σ⁻¹ · 1 / (1ᵀ · Σ⁻¹ · 1)
```

computed on the 30-bar rolling return covariance matrix using `numpy.linalg.pinv`
for numerical stability. The blending coefficient of 0.5 is intentionally
symmetric for this baseline — the agent and the classical solver each contribute
equally to the final allocation.

#### Freqtrade integration hooks

| Hook | Behaviour |
|------|-----------|
| `populate_indicators()` | Runs Layer 1 + 2, writes `aof_conviction` and `target_weight` to the DataFrame |
| `populate_entry_trend()` | `enter_long = 1` when `target_weight > 0.05` |
| `populate_exit_trend()` | `exit_long = 1` when `target_weight ≤ 0.05` |
| `custom_stake_amount()` | Initial position size = `target_weight × total_wallet` |
| `adjust_trade_position()` | Rebalances when drift exceeds 2 % of wallet, identical to the ONS / MinVar pattern |

`position_adjustment_enable = True` and `max_entry_position_adjustment = -1`
allow unlimited rebalancing, matching the existing portfolio strategy conventions.

---

## 3. Docker & Import Fixes

### The core problem

Freqtrade loads strategies from `user_data/strategies/` and runs them in an
execution context where only the `freqtrade` package and standard library are
reliably on `sys.path`. Our custom `aof/` and `alpha/` packages live at the
project root — two directory levels above the strategy file — and are invisible
to both the local Freqtrade runner and the Docker container unless explicitly
registered.

### Fix A — `sys.path` injection in `AOF_Portfolio.py`

At the very top of the strategy file, before any `from aof` or `from alpha`
import, the following block is executed:

```python
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
```

`__file__` always resolves to the strategy file itself
(`…/user_data/strategies/AOF_Portfolio.py`), so three `.parent` steps reliably
climb to the project root regardless of the current working directory or how
`portbench` was invoked. The `if` guard is idempotent — repeated imports do not
duplicate the path entry. Critically, this requires no changes to upstream
Freqtrade files, no environment variables, and no modifications to the
`docker-compose.yml`.

### Fix B — `docker-compose.override.yml`

Inside the Docker container, the Freqtrade base image uses `/freqtrade` as its
working directory. Only `./user_data` is mounted by the main `docker-compose.yml`.
`aof/` and `alpha/` are therefore invisible to the container at runtime.

`docker-compose.override.yml` extends the `portfoliobench` service by appending
two additional bind mounts:

```yaml
services:
  portfoliobench:
    volumes:
      - "./aof:/freqtrade/aof"
      - "./alpha:/freqtrade/alpha"
```

Docker Compose automatically merges any `docker-compose.override.yml` present
in the same directory — no CLI flags are needed. When the container starts,
`/freqtrade/aof` and `/freqtrade/alpha` become live mirrors of the host
directories. The `sys.path` injection then adds `/freqtrade` (the resolved
project root inside the container), and Python finds both packages exactly where
it expects them.

The file is listed in `.gitignore` under an explicit `docker-compose.override.yml`
entry (the existing `docker-compose-*.yml` glob uses a hyphen and would not have
matched the dot-separator variant). This keeps it as a purely local machine
configuration that will never be pushed upstream, preserving the clean fork
structure.

### Fix C — `user_data/requirements.txt` + Dockerfile

`gymnasium` and `stable-baselines3` must be installed inside the Docker image
itself (not just on the host) so that `AOFAgent.load()` and `RLPortfolioEnv`
can be instantiated at container runtime.

`user_data/requirements.txt` pins the exact versions:
```
gymnasium==1.2.3
stable-baselines3==2.7.1
```

The Dockerfile gains a single new build step:
```dockerfile
COPY user_data/requirements.txt /tmp/requirements-custom.txt
RUN pip install --no-cache-dir -r /tmp/requirements-custom.txt
```

This bakes the packages into the image layer at build time (`docker compose up --build`).
Using a separate requirements file rather than hard-coding the `pip install`
command makes it easy to add future AOF dependencies without touching the
Dockerfile again.

### Fix D — Python 3.13 argparse break (`freqtrade/commands/arguments.py`)

Python 3.13 made `argparse` stricter: passing `dest=` to a positional argument
(one whose CLI string has no `--` prefix) now raises
`ValueError: dest supplied twice for positional argument`. The `workflow_file`
argument in `cli_options.py` was declared as a bare positional
(`Arg("workflow_file", ...)`), but `_build_args()` unconditionally passed
`dest=val` to every `add_argument` call, crashing at subcommand registration
time and breaking **every** `portbench` command — not just `workflow`.

The fix adds a one-line guard in `_build_args()`:

```python
is_positional = all(not c.startswith("-") for c in opt.cli)
if is_positional:
    parser.add_argument(*opt.cli, help=help_text, **options)
else:
    parser.add_argument(*opt.cli, dest=val, help=help_text, **options)
```

For positional arguments argparse derives `dest` directly from the argument
name, so omitting the explicit `dest=` is both correct and backwards-compatible.
The existing `portbench workflow <file>` positional syntax is preserved unchanged.

---

## Quick-start reference

```bash
# Install RL dependencies locally (one-time)
pip install 'gymnasium==1.2.3' 'stable-baselines3==2.7.1'

# Train the agent on AAPL daily data
python -m aof.train --pair AAPL/USD --timeframe 1d --timesteps 200000

# Run the integration test (no feather files or trained model needed)
python scripts/test_aof_local.py

# Backtest via Freqtrade
portbench backtesting \
  --strategy AOF_Portfolio \
  --strategy-path ./user_data/strategies \
  --timeframe 1d --timerange 20230101-20260101 \
  --pairs AAPL/USD

# Run via pipeline orchestrator
python -c "
from pipeline.config import PresetConfigs
from pipeline.orchestrator import run_pipeline
run_pipeline(PresetConfigs.aof_single_asset(['AAPL/USD']))
"

# Docker (rebuild required after Dockerfile change)
docker compose up --build
```
