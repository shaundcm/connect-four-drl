# 🎮 Connect Four DRL

A deep reinforcement learning agent that learns to play Connect Four through **PPO + self-play**, built entirely from scratch in PyTorch — no gym, no pre-built environments.

---

## Overview

This project implements a complete DRL pipeline for Connect Four:

- **Custom environment** — a clean, dependency-free 6×7 board implementation with legal-move masking and player-perspective observations
- **AlphaZero-style CNN** — 3-channel board input → 5 residual blocks → dual **policy head** (7-dim softmax) + **value head** (scalar tanh)
- **PPO training** — clipped surrogate objective with GAE-λ advantage estimation, entropy regularization, and gradient clipping
- **Self-play with opponent pool** — agent trains against a rolling pool of past snapshots to prevent strategy collapse and encourage diverse play
- **Minimax adversary** — depth-4 alpha-beta pruning opponent used for evaluation benchmarking
- **Interactive play** — play against the trained agent directly in the notebook

---

## Architecture

```
Input: (B, 3, 6, 7)
  ch0 — current player's pieces
  ch1 — opponent's pieces
  ch2 — all-ones (side indicator)

→ Input Conv (3 → 128ch, 3×3, BN + ReLU)
→ 5× Residual Block (128ch, 3×3)
→ ┌─────────────────────┐
   │  Policy Head        │  → (B, 7) action probs
   │  Value Head         │  → (B, 1) position value ∈ [-1, +1]
   └─────────────────────┘
```

**Total parameters:** ~1.8M

---

## Training

| Hyperparameter | Value |
|---|---|
| Learning rate | 3e-4 |
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clip ε | 0.2 |
| Entropy coefficient | 0.015 |
| PPO epochs per update | 4 |
| Mini-batch size | 256 |
| Games per iteration | 32 |
| Total iterations | 500 |
| Opponent pool size | 8 snapshots |

Training runs in **~35 minutes on a Colab T4 GPU** (~16,000 self-play games total).

---

## Results

Evaluated over 200 games vs random and 60–100 games vs Minimax at varying depths:

| Opponent | Win Rate |
|---|---|
| Random Agent | ~95%+ |
| Minimax depth-2 | ~80%+ |
| Minimax depth-4 | ~60%+ |
| Minimax depth-6 | ~40%+ |

The agent also passes basic tactical awareness tests: taking immediate wins, blocking opponent three-in-a-rows, and preferring center columns on empty boards.

---

## Getting Started

Open the notebook in Google Colab. All dependencies (PyTorch, NumPy, Matplotlib, ipywidgets) are pre-installed.

**Recommended runtime:** T4 GPU (`Runtime → Change runtime type → T4 GPU`)

Run all cells top-to-bottom. Training begins automatically and logs progress every 10 iterations with live plots.

To play against the trained agent after training completes:

```python
play_vs_agent(best_net, human_player=-1)   # You = Yellow 🟡
play_vs_agent(best_net, human_player=1)    # You = Red 🔴 (goes first)
```

To watch the agent play against Minimax:

```python
watch_game(NetworkAgent(best_net), minimax_agent)
```

To resume training from a checkpoint:

```python
net, agent, history, start_iter = load_checkpoint('/content/c4_checkpoint_iter100.pt')
```

---

## Project Structure

The notebook is self-contained and organized into the following sections:

1. **Setup & Imports**
2. **Connect Four Environment** — custom env, legal moves, win detection, rendering
3. **Neural Network Architecture** — residual CNN with policy + value heads
4. **PPO Agent** — rollout buffer, GAE computation, clipped update
5. **Minimax Agent** — depth-4 alpha-beta with heuristic evaluation
6. **Self-Play & Opponent Pool** — data collection and snapshot management
7. **Evaluation Functions** — head-to-head game runner and win-rate tracker
8. **Training Loop** — main PPO + self-play loop with live plotting and checkpointing
9. **Results & Analysis** — final evaluation, win-rate charts, policy visualization, tactical tests
10. **Play Against the Agent** — interactive terminal game and live game viewer

---

## Authors

Deishaun Colins Martin (23PT05) · Devanand K (23PT06)  
PSG College of Technology
