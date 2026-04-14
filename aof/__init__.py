"""Agentic Optimization Framework (AOF) — single-asset baseline.

Package layout
--------------
aof/
  environment.py   — Layer 2: gymnasium RL environment (state, action, reward)
  agent.py         — Layer 2: PPO agent wrapper (train + predict)
  train.py         — Training entry-point script
  models/          — Saved model weights (aof_agent.zip written by train.py)

See Instructions.md for the full architecture specification.
"""
