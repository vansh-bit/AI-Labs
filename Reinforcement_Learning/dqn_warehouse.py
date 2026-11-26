"""
Part II: Single-Robot Deep Q-Network (DQN) in PyTorch
Course: Artificial Intelligence (CS F407)
Reference: RL_lab_2026.pdf (Section 6, Task 6)
"""

from __future__ import annotations

import os
import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from q_learning_warehouse import (
    ACTION_NAMES,
    DEFAULT_GOAL,
    DEFAULT_START,
    GRID_SIZE,
    NUM_ACTIONS,
    NUM_STATES,
    OBSTACLES,
    SingleRobotWarehouseEnv,
    evaluate_greedy_q,
    linear_epsilon,
    moving_average,
    state_to_pos,
    train_q_learning,
)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_one_hot_state(state_idx: int, num_states: int = NUM_STATES) -> np.ndarray:
    """Encode flat state index (5*r + c) as a length-25 float32 one-hot vector."""
    vec = np.zeros(num_states, dtype=np.float32)
    vec[state_idx] = 1.0
    return vec


class QNetwork(nn.Module):
    """Feedforward MLP mapping state representation to action Q-values (no softmax)."""

    def __init__(self, input_dim: int = NUM_STATES, output_dim: int = NUM_ACTIONS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity FIFO experience replay buffer."""

    def __init__(self, capacity: int = 20_000) -> None:
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def push(
        self,
        state_vec: np.ndarray,
        action: int,
        reward: float,
        next_state_vec: np.ndarray,
        terminated: bool,
    ) -> None:
        self.buffer.append((state_vec, action, reward, next_state_vec, terminated))

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = rng.choice(len(self.buffer), size=batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*(self.buffer[i] for i in indices))
        return (
            torch.from_numpy(np.asarray(states, dtype=np.float32)),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.from_numpy(np.asarray(next_states, dtype=np.float32)),
            torch.tensor(dones, dtype=torch.float32),
        )


def compute_td_loss(
    online_net: nn.Module,
    target_net: nn.Module,
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute mean-squared Bellman TD error for a batch of transitions.
    - Recorded action Q-values selected via gather(1, actions.unsqueeze(1)).
    - Target values computed inside torch.no_grad() using target_net so no gradients flow into target_net.
    - Continuation term suppressed ONLY when dones == 1.0 (true termination).
    """
    q_values = online_net(states)
    q_selected = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_max = target_net(next_states).max(dim=1).values
        targets = rewards + gamma * (1.0 - dones) * next_q_max

    loss = F.mse_loss(q_selected, targets)
    return loss, q_selected, targets


def select_dqn_action(
    online_net: nn.Module,
    state_vec: np.ndarray,
    epsilon: float,
    num_actions: int,
    rng: np.random.Generator,
    deterministic: bool = False,
) -> int:
    """Epsilon-greedy action selection (or deterministic greedy when deterministic=True)."""
    if (not deterministic) and (rng.random() < epsilon):
        return int(rng.integers(0, num_actions))
    with torch.no_grad():
        state_t = torch.from_numpy(state_vec).unsqueeze(0)
        q_vals = online_net(state_t).squeeze(0).numpy()
    if deterministic:
        return int(np.argmax(q_vals))
    max_val = np.max(q_vals)
    best_actions = np.flatnonzero(np.isclose(q_vals, max_val))
    return int(rng.choice(best_actions))


@dataclass
class DQNTrainingHistory:
    episode_returns: List[float]
    episode_successes: List[float]
    episode_timeouts: List[float]
    episode_invalid_moves: List[int]
    episode_lengths: List[int]
    step_epsilons: List[float]
    losses: List[float]


def run_dqn_loss_unit_tests() -> None:
    """
    Verify DQN TD targets, recorded-action gathering, and target-network gradient isolation
    on non-terminal, terminal, and truncated synthetic examples before training.
    """
    print("=" * 72)
    print("TASK 6 PRE-TRAINING UNIT TESTS: TD LOSS & GRADIENT ISOLATION")
    print("=" * 72)

    class ConstantTargetNet(nn.Module):
        def __init__(self, max_val: float) -> None:
            super().__init__()
            self.dummy_param = nn.Parameter(torch.ones(1))
            self.max_val = max_val

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch = x.shape[0]
            # Action 2 has max_val; others are lower
            out = torch.zeros((batch, NUM_ACTIONS), dtype=torch.float32) * self.dummy_param
            out[:, 2] = self.max_val
            return out

    set_global_seed(7)
    online_net = QNetwork()
    target_net = ConstantTargetNet(max_val=2.0)

    # Batch of 3 transitions: [non-terminal, terminal, truncated (d=0)]
    s = torch.eye(NUM_STATES, dtype=torch.float32)[:3]
    s_next = torch.eye(NUM_STATES, dtype=torch.float32)[3:6]
    actions = torch.tensor([1, 3, 0], dtype=torch.long)
    rewards = torch.tensor([1.0, 5.0, 1.0], dtype=torch.float32)
    # True termination ONLY for index 1; index 0 (non-term) and index 2 (truncated) have done=0.0
    dones = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

    loss, q_sel, targets = compute_td_loss(
        online_net, target_net, s, actions, rewards, s_next, dones, gamma=0.95
    )

    expected_targets = torch.tensor([2.9, 5.0, 2.9], dtype=torch.float32)
    assert torch.allclose(targets, expected_targets, atol=1e-6), f"Got {targets}"

    # Verify recorded action selection matches online_net(s)[i, actions[i]]
    with torch.no_grad():
        full_q = online_net(s)
        manual_sel = torch.stack([full_q[i, actions[i]] for i in range(3)])
    assert torch.allclose(q_sel, manual_sel, atol=1e-6)

    # Verify MSE value and gradient flow
    manual_loss = torch.mean((manual_sel - expected_targets) ** 2)
    assert torch.isclose(loss, manual_loss, atol=1e-6)

    online_net.zero_grad()
    target_net.zero_grad()
    loss.backward()

    online_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in online_net.parameters())
    target_grad_is_none = all(p.grad is None for p in target_net.parameters())
    assert online_has_grad, "Online network should receive gradients"
    assert target_grad_is_none, "Target network must NOT receive gradients"

    print(f"  [PASS] Computed targets : {targets.tolist()} (expected [2.9, 5.0, 2.9])")
    print(f"  [PASS] Recorded Q(s, a) : {[round(x, 4) for x in q_sel.detach().tolist()]}")
    print(f"  [PASS] MSE TD Loss      : {loss.item():.6f} (matches manual {manual_loss.item():.6f})")
    print("  [PASS] Gradient check   : online_net has gradients; target_net gradients are None")


def train_single_dqn(
    env: SingleRobotWarehouseEnv,
    total_steps: int = 12_000,
    decay_fraction: float = 0.80,
    replay_capacity: int = 20_000,
    batch_size: int = 64,
    warmup_steps: int = 500,
    update_freq: int = 4,
    target_sync_freq: int = 250,
    lr: float = 1e-3,
    gamma: float = 0.95,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    seed: int = 7,
) -> Tuple[QNetwork, DQNTrainingHistory]:
    """Train single-robot DQN using experience replay and periodic target network updates."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    online_net = QNetwork(NUM_STATES, NUM_ACTIONS)
    target_net = QNetwork(NUM_STATES, NUM_ACTIONS)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(online_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=replay_capacity)

    decay_steps = int(total_steps * decay_fraction)

    ep_returns: List[float] = []
    ep_successes: List[float] = []
    ep_timeouts: List[float] = []
    ep_invalids: List[int] = []
    ep_lengths: List[int] = []
    step_epsilons: List[float] = []
    losses: List[float] = []

    state = env.reset()
    state_vec = encode_one_hot_state(state)
    cur_ret = 0.0
    cur_invalid = 0
    optimizer_updates = 0

    for step in range(total_steps):
        eps = linear_epsilon(step, decay_steps, eps_start, eps_end)
        step_epsilons.append(eps)

        action = select_dqn_action(online_net, state_vec, eps, NUM_ACTIONS, rng, deterministic=False)
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state_vec = encode_one_hot_state(next_state)

        # Store transition using next_state from before reset; done flag = terminated ONLY
        replay.push(state_vec, action, reward, next_state_vec, terminated)
        cur_ret += reward
        if info["invalid_move"]:
            cur_invalid += 1

        if (step + 1) >= warmup_steps and (step + 1) % update_freq == 0 and len(replay) >= batch_size:
            b_s, b_a, b_r, b_ns, b_d = replay.sample(batch_size, rng)
            loss, _, _ = compute_td_loss(online_net, target_net, b_s, b_a, b_r, b_ns, b_d, gamma=gamma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            optimizer_updates += 1

            if optimizer_updates % target_sync_freq == 0:
                target_net.load_state_dict(online_net.state_dict())

        if terminated or truncated:
            ep_returns.append(cur_ret)
            ep_successes.append(1.0 if terminated else 0.0)
            ep_timeouts.append(1.0 if truncated else 0.0)
            ep_invalids.append(cur_invalid)
            ep_lengths.append(env.steps)

            state = env.reset()
            state_vec = encode_one_hot_state(state)
            cur_ret = 0.0
            cur_invalid = 0
        else:
            state = next_state
            state_vec = next_state_vec

    history = DQNTrainingHistory(
        episode_returns=ep_returns,
        episode_successes=ep_successes,
        episode_timeouts=ep_timeouts,
        episode_invalid_moves=ep_invalids,
        episode_lengths=ep_lengths,
        step_epsilons=step_epsilons,
        losses=losses,
    )
    return online_net, history


def evaluate_greedy_dqn(
    env: SingleRobotWarehouseEnv,
    online_net: QNetwork,
    start_pos: Optional[Tuple[int, int]] = None,
) -> Dict[str, object]:
    """Evaluate trained single-robot DQN deterministically (epsilon=0, no updates)."""
    online_net.eval()
    rng = np.random.default_rng(0)
    state = env.reset(start_pos=start_pos)
    trajectory: List[Tuple[int, int]] = [state_to_pos(state)]
    actions_taken: List[str] = []
    total_return = 0.0
    invalid_count = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        state_vec = encode_one_hot_state(state)
        action = select_dqn_action(online_net, state_vec, 0.0, NUM_ACTIONS, rng, deterministic=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        actions_taken.append(ACTION_NAMES[action])
        trajectory.append(state_to_pos(next_state))
        total_return += reward
        if info["invalid_move"]:
            invalid_count += 1
        state = next_state

    return {
        "success": terminated,
        "timeout": truncated,
        "steps": env.steps,
        "return": total_return,
        "invalid_moves": invalid_count,
        "trajectory": trajectory,
        "actions": actions_taken,
    }


def plot_part2_results(
    history: DQNTrainingHistory,
    trajectory: List[Tuple[int, int]],
    save_path: str,
    window: int = 50,
) -> None:
    """Plot single-robot DQN episode returns, TD loss, and greedy trajectory."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ret_arr = np.asarray(history.episode_returns, dtype=np.float64)
    suc_arr = np.asarray(history.episode_successes, dtype=np.float64)
    if len(ret_arr) >= window:
        ma_ret = moving_average(ret_arr, window)
        x_ma = np.arange(window, len(ret_arr) + 1)
    else:
        ma_ret = ret_arr
        x_ma = np.arange(1, len(ret_arr) + 1)

    axes[0].plot(ret_arr, color="#bcbddc", alpha=0.4, label="Episode Return")
    axes[0].plot(x_ma, ma_ret, color="#54278f", linewidth=2, label=f"{window}-ep Moving Avg")
    axes[0].set_title(f"Single-Robot DQN: Return ({len(ret_arr)} eps)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    loss_arr = np.asarray(history.losses, dtype=np.float64)
    if len(loss_arr) >= 50:
        ma_loss = moving_average(loss_arr, 50)
        x_l = np.arange(50, len(loss_arr) + 1)
        axes[1].plot(loss_arr, color="#fdd0a2", alpha=0.35, label="Batch MSE Loss")
        axes[1].plot(x_l, ma_loss, color="#d94801", linewidth=2, label="50-update MA")
    else:
        axes[1].plot(loss_arr, color="#d94801", label="Batch MSE Loss")
    axes[1].set_title("Single-Robot DQN: TD Loss")
    axes[1].set_xlabel("Optimizer Update")
    axes[1].set_ylabel("MSE Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    ax_g = axes[2]
    grid_img = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in OBSTACLES:
        grid_img[r, c] = 1.0
    ax_g.imshow(grid_img, cmap="Greys", vmin=0, vmax=1.2)
    for x in range(GRID_SIZE + 1):
        ax_g.axhline(x - 0.5, color="black", linewidth=0.8)
        ax_g.axvline(x - 0.5, color="black", linewidth=0.8)

    ys = [p[0] for p in trajectory]
    xs = [p[1] for p in trajectory]
    ax_g.plot(xs, ys, "-o", color="#6a51a3", linewidth=2.5, markersize=8, label="DQN Greedy Path")
    ax_g.scatter([DEFAULT_START[1]], [DEFAULT_START[0]], color="#2ca02c", s=160, zorder=5, label="Start (2,0)")
    ax_g.scatter([DEFAULT_GOAL[1]], [DEFAULT_GOAL[0]], color="#d62728", marker="*", s=240, zorder=6, label="Goal (2,4)")
    ax_g.set_title(f"DQN Greedy Trajectory ({len(trajectory) - 1} steps)")
    ax_g.set_xticks(range(GRID_SIZE))
    ax_g.set_yticks(range(GRID_SIZE))
    ax_g.set_xlabel("Column")
    ax_g.set_ylabel("Row")
    ax_g.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    run_dqn_loss_unit_tests()

    env = SingleRobotWarehouseEnv()
    dqn_net, dqn_hist = train_single_dqn(env, total_steps=12_000, seed=7)
    dqn_eval = evaluate_greedy_dqn(env, dqn_net)
    dqn_extra = evaluate_greedy_dqn(env, dqn_net, start_pos=(0, 0))

    q_table, _ = train_q_learning(env, num_episodes=1500, decay_episodes=1200, seed=7)
    q_eval = evaluate_greedy_q(env, q_table)

    print("\n" + "=" * 72)
    print("TASK 6: SINGLE-ROBOT DQN TRAINING & COMPARISON WITH Q-TABLE")
    print("=" * 72)
    print(f"Total episodes completed in 12,000 steps: {len(dqn_hist.episode_returns)}")
    print(f"Total optimizer updates                 : {len(dqn_hist.losses)}")
    print(f"Mean return (last 50 eps)               : {np.mean(dqn_hist.episode_returns[-50:]):.3f}")
    print(f"Success rate (last 50 eps)              : {np.mean(dqn_hist.episode_successes[-50:]) * 100:.1f}%")

    print("\nDQN Greedy Evaluation (default start (2,0)):")
    print(f"  Success     : {dqn_eval['success']}")
    print(f"  Steps       : {dqn_eval['steps']}")
    print(f"  Return      : {dqn_eval['return']:.2f}")
    print(f"  Invalid     : {dqn_eval['invalid_moves']}")
    print(f"  Actions     : {dqn_eval['actions']}")
    print(f"  Trajectory  : {dqn_eval['trajectory']}")
    print(f"  Matches Q-table greedy route? {dqn_eval['trajectory'] == q_eval['trajectory']}")

    print(
        f"\nDQN Additional Start (0, 0) without retraining: "
        f"success={dqn_extra['success']}, steps={dqn_extra['steps']}, "
        f"invalid={dqn_extra['invalid_moves']}, path={dqn_extra['trajectory']}"
    )

    plot_path = os.path.join(SCRIPT_DIR, "plots", "part2_dqn_single.png")
    plot_part2_results(dqn_hist, dqn_eval["trajectory"], plot_path, window=50)
    print(f"\nSaved Part II plot to: {plot_path}")


if __name__ == "__main__":
    main()
