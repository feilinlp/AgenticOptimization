"""AOF Layer 2 — PPO Agent Wrapper.

Wraps stable_baselines3 PPO for training and inference.  The agent is the
learned policy π(a | s) that maps a risk-feature observation to a conviction
scalar in [-1, 1].

The model is serialised to ``aof/models/aof_agent.zip`` by ``train()``, and
loaded back by ``load()`` for inference inside the portfolio strategy.

Usage — training
----------------
    from aof.environment import RLPortfolioEnv
    from aof.agent import AOFAgent

    env = RLPortfolioEnv(df)
    agent = AOFAgent(env=env)
    agent.train(total_timesteps=200_000)

Usage — inference
-----------------
    agent = AOFAgent()
    agent.load()
    conviction = agent.predict(observation)  # float ∈ [-1, 1]
"""

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "aof_agent"


class AOFAgent:
    """PPO agent wrapper for AOF Layer 2.

    Parameters
    ----------
    env : gymnasium.Env or None
        Training environment.  Required for ``train()``, not for ``predict()``.
    model_path : Path or str, optional
        File path (without ``.zip`` extension) for saving / loading the model.
        Defaults to ``aof/models/aof_agent``.
    """

    def __init__(self, env=None, model_path: Path = DEFAULT_MODEL_PATH):
        self.env = env
        self.model_path = Path(model_path)
        self.model = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, total_timesteps: int = 200_000, **ppo_kwargs) -> None:
        """Train the PPO agent and persist the model to disk.

        Parameters
        ----------
        total_timesteps : int
            Total environment steps to train for.
        **ppo_kwargs
            Extra keyword arguments forwarded to ``stable_baselines3.PPO``.
        """
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise ImportError(
                "stable_baselines3 is required for training.\n"
                "Install with: pip install stable_baselines3"
            ) from exc

        if self.env is None:
            raise ValueError(
                "An environment (env=) must be provided to train the agent."
            )

        logger.info("Initialising PPO agent …")
        self.model = PPO(
            policy="MlpPolicy",
            env=self.env,
            verbose=1,
            # Hyper-parameters tuned for daily financial time-series
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,   # Mild entropy bonus for exploration
            **ppo_kwargs,
        )

        logger.info(f"Training for {total_timesteps:,} timesteps …")
        self.model.learn(total_timesteps=total_timesteps)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.model_path))
        logger.info(f"Model saved → {self.model_path}.zip")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def load(self, model_path: Path = None) -> None:
        """Load a previously trained model from disk.

        Parameters
        ----------
        model_path : Path or str, optional
            Path to the ``.zip`` model file (omit the extension).
            Defaults to ``aof/models/aof_agent``.
        """
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise ImportError(
                "stable_baselines3 is required.\n"
                "Install with: pip install stable_baselines3"
            ) from exc

        path = Path(model_path) if model_path else self.model_path
        self.model = PPO.load(str(path))
        logger.info(f"AOF agent loaded from {path}.zip")

    def predict(self, observation: np.ndarray) -> float:
        """Return a conviction scalar ∈ [-1, 1] for a single observation.

        Returns 0.0 (neutral / half-invested) when no model is loaded so that
        the portfolio strategy degrades gracefully before training.

        Parameters
        ----------
        observation : np.ndarray
            Flattened feature window of shape (window_size * n_features,).

        Returns
        -------
        float
            Conviction value in [-1, 1].
        """
        if self.model is None:
            return 0.0

        action, _ = self.model.predict(observation, deterministic=True)
        return float(np.clip(action[0], -1.0, 1.0))

    @property
    def is_loaded(self) -> bool:
        """True if a trained model is currently in memory."""
        return self.model is not None
