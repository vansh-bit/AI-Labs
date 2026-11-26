# Reinforcement Learning and Deep RL

## Overview
This directory contains the complete laboratory submission for **Reinforcement Learning and Deep RL** (`RL_lab_2026.pdf`), progressing from tabular Q-learning to Deep Q-Networks (DQN) and a two-robot collision-avoiding joint controller in a $5 \times 5$ two-room warehouse environment.

## Contents
- [`RL_lab_2026.pdf`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/RL_lab_2026.pdf): Laboratory specification document.
- [`q_learning_warehouse.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/q_learning_warehouse.py): Part I — `SingleRobotWarehouseEnv`, Task 4 environment & synthetic TD-update tests, NumPy tabular Q-learning, random baseline comparison, optional zero-$\varepsilon$ investigation, and training/trajectory plots.
- [`dqn_warehouse.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/dqn_warehouse.py): Part II — PyTorch `QNetwork` (`25 -> 64 -> 64 -> 5`), `ReplayBuffer`, target network synchronization, Task 6 pre-training TD-loss & gradient-isolation unit tests, and single-robot DQN training & comparison.
- [`two_robot_dqn.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/two_robot_dqn.py): Part III & Task 8 — `TwoRobotWarehouseEnv` with simultaneous movement and collision detection, Task 7 pre-training collision/goal-staying tests, `50 -> 64 -> 64 -> 25` joint DQN training, time-labeled trajectory visualization, and cross-controller evaluation on default and unseen starts.
- [`rl_notebook.ipynb`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/rl_notebook.ipynb): Interactive Jupyter notebook covering Parts I–III and Task 8.
- [`SUBMISSION_REPORT.md`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/SUBMISSION_REPORT.md): Comprehensive laboratory report answering Tasks 1–8, reflection questions, and the RLHF connection.
- `plots/`: Generated training curves and trajectory visualizations (`part1_q_learning.png`, `part2_dqn_single.png`, `part3_two_robot_dqn.png`).

## Quick Execution
Run each stage sequentially from the repository root:
```bash
python3 Reinforcement_Learning/q_learning_warehouse.py
python3 Reinforcement_Learning/dqn_warehouse.py
python3 Reinforcement_Learning/two_robot_dqn.py
```
