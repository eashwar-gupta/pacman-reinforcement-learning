# Pacman Reinforcement Learning Agent

A Python implementation of Q-Learning and Approximate Q-Learning agents that teach Pacman to play autonomously through trial and error — no hardcoded rules, just pure reward-based learning.

---

## What This Project Does

The agent starts with zero knowledge of the game. Through thousands of episodes, it learns which actions lead to higher scores by updating Q-values after every move. By the end of training, it wins over 90% of games without any human guidance.

---

## Agents Implemented

### Q-Learning Agent
A model-free agent that learns a Q-value for every `(state, action)` pair it encounters.

After each move, it updates its knowledge using the Bellman equation:

```
Q(s, a) ← (1 - α) · Q(s, a)  +  α · [r + γ · max Q(s', a')]
```

Where:
- `α` = learning rate (how fast to update)
- `γ` = discount factor (how much future rewards matter)
- `r` = reward received after taking action `a`

---

### Epsilon-Greedy Exploration
The agent balances exploration vs exploitation:

```
With probability ε  →  take a random action  (explore)
With probability 1-ε  →  take the best known action  (exploit)
```

Early in training, ε is high so the agent explores broadly. As training progresses, ε drops and the agent exploits what it has learned.

---

### Approximate Q-Learning Agent
The standard Q-table breaks down on large maps — too many unique states to store. The Approximate Q-Agent solves this by learning **weights for features** instead:

```
Q(s, a) = f₁(s,a)·w₁ + f₂(s,a)·w₂ + ... + fₙ(s,a)·wₙ
```

Weight update rule:
```
wᵢ ← wᵢ + α · [r + γ · max Q(s',a') − Q(s,a)] · fᵢ(s,a)
```

This lets the agent **generalise** — learning that running into a ghost is bad regardless of where on the map it happens.

---

### Value Iteration Agent
An offline planning agent that computes optimal policies before interacting with the environment by solving the Bellman optimality equation iteratively:

```
V(s) ← max_a Σ T(s,a,s') · [R(s,a,s') + γ · V(s')]
```

---

## Results

| Agent | Map | Training Episodes | Win Rate |
|---|---|---|---|
| Q-Learning (tabular) | smallGrid | 2,000 | ≥ 80% |
| Approximate Q-Learning | mediumGrid | 50 | ≥ 90% |
| Approximate Q-Learning | mediumClassic | 50 | ~100% |

The Approximate agent reaches higher win rates with **40x fewer training episodes** by generalising across states.

---

## How to Run

```bash
# Tabular Q-Learning on small grid
python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid

# Approximate Q-Learning on medium grid
python pacman.py -p ApproximateQAgent -a extractor=SimpleExtractor -x 50 -n 60 -l mediumGrid

# Watch the agent play after training
python pacman.py -p PacmanQAgent -n 10 -l smallGrid -a numTraining=10

# Interactive GridWorld to visualise Q-values
python gridworld.py -a q -k 100
```

---

## Project Structure

```
├── qlearningAgents.py        # Core work — Q-Learning, ApproximateQAgent
├── valueIterationAgents.py   # Core work — Value Iteration, Policy Computation
├── analysis.py               # Core work — MDP parameter analysis
├── learningAgents.py         # Base agent classes (UC Berkeley framework)
├── mdp.py                    # MDP interface (UC Berkeley framework)
└── pacmanAgents.py           # Baseline agents (UC Berkeley framework)
```

---

## Key Concepts

| Concept | Role in Project |
|---|---|
| Markov Decision Process | Models the game as states, actions, rewards |
| Q-Learning | Learns action values from experience |
| Epsilon-Greedy | Balances exploration and exploitation |
| Approximate Q-Learning | Scales to large state spaces via feature weights |
| Value Iteration | Offline optimal policy computation |
| Discount Factor (γ) | Controls preference for immediate vs future rewards |

---

## Tech Stack

`Python 3.9+` · `Object-Oriented Design` · `Reinforcement Learning` · `MDP` · `UC Berkeley Pacman Framework`

---

## Academic Context

Built as part of **COSC1127/3117 — Artificial Intelligence** at RMIT University (Master of Artificial Intelligence, 2025).  
Framework based on UC Berkeley's CS188 Pacman Projects.

*Core RL logic in `qlearningAgents.py`, `valueIterationAgents.py`, and `analysis.py` written independently.*
