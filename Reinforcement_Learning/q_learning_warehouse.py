"""
Part I: Single-Robot Warehouse MDP and Tabular Q-Learning Agent
Course: Artificial Intelligence (CS F407)
Reference: RL_lab_2026.pdf (Sections 4 & 5)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Warehouse Grid Constants
GRID_SIZE = 5
NUM_STATES = GRID_SIZE * GRID_SIZE  # 25 states, indexed as 5 * r + c
OBSTACLES = frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})
DEFAULT_START = (2, 0)
DEFAULT_GOAL = (2, 4)
MAX_STEPS = 40

# Action Codes: 0=Up, 1=Down, 2=Left, 3=Right, 4=Wait
ACTION_NAMES = ("up", "down", "left", "right", "wait")
ACTION_DELTAS = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1),   # right
    4: (0, 0),   # wait
}
NUM_ACTIONS = len(ACTION_NAMES)


def pos_to_state(pos: Tuple[int, int]) -> int:
    """Map grid coordinates (r, c) to flat Q-table index 5*r + c."""
    r, c = pos
    return GRID_SIZE * r + c


def state_to_pos(state: int) -> Tuple[int, int]:
    """Map flat Q-table index back to grid coordinates (r, c)."""
    return divmod(state, GRID_SIZE)


class SingleRobotWarehouseEnv:
    """5x5 two-room warehouse gridworld for single-robot navigation."""

    def __init__(
        self,
        start: Tuple[int, int] = DEFAULT_START,
        goal: Tuple[int, int] = DEFAULT_GOAL,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.grid_size = GRID_SIZE
        self.obstacles = OBSTACLES
        self.default_start = start
        self.goal = goal
        self.max_steps = max_steps
        self.pos: Tuple[int, int] = start
        self.steps: int = 0

    def reset(self, start_pos: Optional[Tuple[int, int]] = None) -> int:
        """Reset episode to default start or an explicit free cell."""
        pos = self.default_start if start_pos is None else start_pos
        if not self._in_bounds(pos) or pos in self.obstacles:
            raise ValueError(f"Invalid start position {pos}")
        self.pos = pos
        self.steps = 0
        return pos_to_state(self.pos)

    def _in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, object]]:
        """Execute one action and return (next_state, reward, terminated, truncated, info)."""
        if action not in ACTION_DELTAS:
            raise ValueError(f"Invalid action code: {action}")

        dr, dc = ACTION_DELTAS[action]
        r, c = self.pos
        candidate = (r + dr, c + dc)
        self.steps += 1

        invalid_move = False
        if action != 4 and (not self._in_bounds(candidate) or candidate in self.obstacles):
            # Obstacle or boundary move leaves the robot in place
            next_pos = self.pos
            invalid_move = True
        else:
            next_pos = candidate

        self.pos = next_pos

        if self.pos == self.goal:
            reward = 10.0
            terminated = True
        elif invalid_move:
            reward = -1.0
            terminated = False
        else:
            reward = -0.1
            terminated = False

        truncated = (not terminated) and (self.steps >= self.max_steps)

        info = {
            "pos": self.pos,
            "invalid_move": invalid_move,
            "steps": self.steps,
        }
        return pos_to_state(self.pos), reward, terminated, truncated, info

    def inspect_single_step(
        self, start_pos: Tuple[int, int], action_name_or_id: str | int
    ) -> Tuple[Tuple[int, int], float, bool, bool, bool]:
        """Separate test mode: place robot at start_pos, apply one action, and inspect outcome."""
        if isinstance(action_name_or_id, str):
            action = ACTION_NAMES.index(action_name_or_id.lower())
        else:
            action = action_name_or_id
        self.reset(start_pos=start_pos)
        next_state, reward, terminated, truncated, info = self.step(action)
        return state_to_pos(next_state), reward, terminated, truncated, bool(info["invalid_move"])


def epsilon_greedy_action(
    q_table: np.ndarray,
    state: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Choose random action with prob epsilon, else greedy with random tie-breaking."""
    if rng.random() < epsilon:
        return int(rng.integers(0, NUM_ACTIONS))
    q_values = q_table[state]
    max_val = np.max(q_values)
    best_actions = np.flatnonzero(np.isclose(q_values, max_val))
    return int(rng.choice(best_actions))


def greedy_action_deterministic(q_table: np.ndarray, state: int) -> int:
    """Deterministic greedy action selection with fixed lowest-index tie-breaking."""
    return int(np.argmax(q_table[state]))


def q_learning_update(
    q_table: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    terminated: bool,
    alpha: float = 0.2,
    gamma: float = 0.95,
) -> Tuple[float, float]:
    """
    Perform one tabular Q-learning update in place and return (td_target, updated_q).
    Note: Only true termination suppresses the bootstrap term; truncation still bootstraps.
    """
    if terminated:
        target = reward
    else:
        target = reward + gamma * float(np.max(q_table[next_state]))
    q_table[state, action] += alpha * (target - q_table[state, action])
    return float(target), float(q_table[state, action])


@dataclass
class QTrainingHistory:
    episode_returns: np.ndarray
    episode_successes: np.ndarray
    episode_timeouts: np.ndarray
    episode_invalid_moves: np.ndarray
    episode_epsilons: np.ndarray
    episode_lengths: np.ndarray


def linear_epsilon(
    step_idx: int,
    decay_steps: int,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
) -> float:
    """Linearly decay epsilon from eps_start to eps_end over decay_steps."""
    if decay_steps <= 0:
        return eps_end
    frac = min(1.0, max(0.0, step_idx / decay_steps))
    return eps_start + frac * (eps_end - eps_start)


def train_q_learning(
    env: SingleRobotWarehouseEnv,
    num_episodes: int = 1500,
    decay_episodes: int = 1200,
    alpha: float = 0.2,
    gamma: float = 0.95,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    seed: int = 7,
) -> Tuple[np.ndarray, QTrainingHistory]:
    """Train tabular Q-learning agent on the warehouse environment."""
    rng = np.random.default_rng(seed)
    q_table = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=np.float64)

    returns = np.zeros(num_episodes, dtype=np.float64)
    successes = np.zeros(num_episodes, dtype=np.float64)
    timeouts = np.zeros(num_episodes, dtype=np.float64)
    invalid_moves = np.zeros(num_episodes, dtype=np.int64)
    epsilons = np.zeros(num_episodes, dtype=np.float64)
    lengths = np.zeros(num_episodes, dtype=np.int64)

    for ep in range(num_episodes):
        eps = linear_epsilon(ep, decay_episodes, eps_start, eps_end)
        epsilons[ep] = eps

        state = env.reset()
        ep_return = 0.0
        ep_invalid = 0
        done = False

        while not done:
            action = epsilon_greedy_action(q_table, state, eps, rng)
            next_state, reward, terminated, truncated, info = env.step(action)
            # Use next_state from before reset; suppress bootstrap only on true termination
            q_learning_update(
                q_table, state, action, reward, next_state, terminated, alpha=alpha, gamma=gamma
            )
            ep_return += reward
            if info["invalid_move"]:
                ep_invalid += 1
            state = next_state
            done = terminated or truncated

        returns[ep] = ep_return
        successes[ep] = 1.0 if terminated else 0.0
        timeouts[ep] = 1.0 if truncated else 0.0
        invalid_moves[ep] = ep_invalid
        lengths[ep] = env.steps

    history = QTrainingHistory(
        episode_returns=returns,
        episode_successes=successes,
        episode_timeouts=timeouts,
        episode_invalid_moves=invalid_moves,
        episode_epsilons=epsilons,
        episode_lengths=lengths,
    )
    return q_table, history


def evaluate_greedy_q(
    env: SingleRobotWarehouseEnv,
    q_table: np.ndarray,
    start_pos: Optional[Tuple[int, int]] = None,
) -> Dict[str, object]:
    """Evaluate learned Q-table deterministically with epsilon=0 and no updates."""
    state = env.reset(start_pos=start_pos)
    trajectory: List[Tuple[int, int]] = [state_to_pos(state)]
    actions_taken: List[str] = []
    total_return = 0.0
    invalid_count = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = greedy_action_deterministic(q_table, state)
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


def evaluate_random_policy(
    env: SingleRobotWarehouseEnv,
    num_episodes: int = 100,
    seed: int = 7,
) -> Dict[str, object]:
    """Run a uniformly random policy baseline for comparison."""
    rng = np.random.default_rng(seed)
    success_steps: List[int] = []
    timeouts = 0
    total_invalid = 0
    returns: List[float] = []

    for _ in range(num_episodes):
        env.reset()
        ep_return = 0.0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = int(rng.integers(0, NUM_ACTIONS))
            _, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            if info["invalid_move"]:
                total_invalid += 1
        returns.append(ep_return)
        if terminated:
            success_steps.append(env.steps)
        else:
            timeouts += 1

    success_count = len(success_steps)
    return {
        "episodes": num_episodes,
        "success_count": success_count,
        "success_rate": success_count / num_episodes,
        "timeout_count": timeouts,
        "timeout_rate": timeouts / num_episodes,
        "mean_steps_if_successful": float(np.mean(success_steps)) if success_steps else None,
        "mean_invalid_moves": total_invalid / num_episodes,
        "total_invalid_moves": total_invalid,
        "mean_return": float(np.mean(returns)),
    }


def run_task4_tests() -> None:
    """Validate environment transitions, truncation cutoff, and synthetic TD updates."""
    print("=" * 72)
    print("TASK 4: ENVIRONMENT AND Q-LEARNING UPDATE VERIFICATION")
    print("=" * 72)

    env = SingleRobotWarehouseEnv()
    env_cases = [
        ((0, 0), "up", (0, 0), -1.0, False),
        ((1, 1), "right", (1, 1), -1.0, False),
        ((2, 1), "right", (2, 2), -0.1, False),
        ((2, 1), "wait", (2, 1), -0.1, False),
        ((2, 3), "right", (2, 4), 10.0, True),
    ]

    for start_pos, act_name, exp_pos, exp_rew, exp_term in env_cases:
        next_pos, reward, terminated, truncated, _ = env.inspect_single_step(start_pos, act_name)
        assert next_pos == exp_pos, f"Expected {exp_pos}, got {next_pos}"
        assert np.isclose(reward, exp_rew), f"Expected {exp_rew}, got {reward}"
        assert terminated == exp_term, f"Expected terminated={exp_term}, got {terminated}"
        assert not truncated
        print(
            f"  [PASS] pos={start_pos}, action={act_name:<5} -> "
            f"next={next_pos}, r={reward:>5.1f}, term={terminated}, trunc={truncated}"
        )

    # 40-step truncation test using Wait action
    env.reset()
    term_flag, trunc_flag = False, False
    for _ in range(MAX_STEPS):
        _, _, term_flag, trunc_flag, _ = env.step(4)  # wait
    assert not term_flag and trunc_flag and env.steps == MAX_STEPS
    print(f"  [PASS] 40-step wait rollout -> steps={env.steps}, term={term_flag}, trunc={trunc_flag}")

    # Synthetic Q-learning update tests
    def make_synthetic_q() -> np.ndarray:
        q = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=np.float64)
        q[0, 1] = 0.4
        q[2, 0] = 2.0  # max_a' Q(s', a') = 2.0
        return q

    # 1) Non-terminal update
    q1 = make_synthetic_q()
    t1, u1 = q_learning_update(q1, state=0, action=1, reward=1.0, next_state=2, terminated=False)
    assert np.isclose(t1, 2.9) and np.isclose(u1, 0.9)
    print(f"  [PASS] Synthetic non-terminal : target={t1:.4f} (exp 2.9000), Q_new={u1:.4f} (exp 0.9000)")

    # 2) Truly terminal update (reward=5)
    q2 = make_synthetic_q()
    t2, u2 = q_learning_update(q2, state=0, action=1, reward=5.0, next_state=2, terminated=True)
    assert np.isclose(t2, 5.0) and np.isclose(u2, 1.32)
    print(f"  [PASS] Synthetic terminal (r=5): target={t2:.4f} (exp 5.0000), Q_new={u2:.4f} (exp 1.3200)")

    # 3) Truncated non-terminal update (still bootstraps!)
    q3 = make_synthetic_q()
    t3, u3 = q_learning_update(q3, state=0, action=1, reward=1.0, next_state=2, terminated=False)
    assert np.isclose(t3, 2.9) and np.isclose(u3, 0.9)
    print(
        f"  [PASS] Synthetic truncated    : target={t3:.4f} (exp 2.9000), Q_new={u3:.4f} (exp 0.9000) "
        "[bootstraps as expected]"
    )


def moving_average(values: np.ndarray, window: int = 50) -> np.ndarray:
    """Compute causal moving average with window size w."""
    if len(values) < window:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="valid")


def render_grid_trajectory(trajectory: List[Tuple[int, int]]) -> str:
    """Render 5x5 warehouse grid showing obstacles, start, goal, and path order."""
    grid = [["." for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    for r, c in OBSTACLES:
        grid[r][c] = "#"
    for step_idx, (r, c) in enumerate(trajectory):
        if (r, c) == DEFAULT_START:
            grid[r][c] = "S"
        elif (r, c) == DEFAULT_GOAL:
            grid[r][c] = "G"
        else:
            grid[r][c] = str(step_idx)
    return "\n".join(" ".join(row) for row in grid)


def plot_part1_results(
    history: QTrainingHistory,
    trajectory: List[Tuple[int, int]],
    save_path: str,
    window: int = 50,
) -> None:
    """Generate moving-average training curves, epsilon schedule, and greedy grid trajectory."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ma_ret = moving_average(history.episode_returns, window)
    ma_suc = moving_average(history.episode_successes, window)
    x_ma = np.arange(window, len(history.episode_returns) + 1)

    axes[0].plot(history.episode_returns, color="#9ecae1", alpha=0.35, label="Episode Return")
    axes[0].plot(x_ma, ma_ret, color="#08519c", linewidth=2, label=f"{window}-ep Moving Avg")
    axes[0].set_title("Tabular Q-Learning: Episode Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(x_ma, ma_suc * 100.0, color="#238b45", linewidth=2, label=f"{window}-ep Success %")
    ax_eps = axes[1].twinx()
    ax_eps.plot(history.episode_epsilons, color="#d94801", linestyle="--", alpha=0.85, label="Epsilon")
    axes[1].set_title("Success Rate & Epsilon Decay")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)", color="#238b45")
    ax_eps.set_ylabel("Epsilon", color="#d94801")
    axes[1].set_ylim(-5, 105)
    axes[1].grid(alpha=0.3)

    # Grid & trajectory plot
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
    ax_g.plot(xs, ys, "-o", color="#1f77b4", linewidth=2.5, markersize=8, label="Greedy Path")
    ax_g.scatter([DEFAULT_START[1]], [DEFAULT_START[0]], color="#2ca02c", s=160, zorder=5, label="Start (2,0)")
    ax_g.scatter([DEFAULT_GOAL[1]], [DEFAULT_GOAL[0]], color="#d62728", marker="*", s=240, zorder=6, label="Goal (2,4)")
    ax_g.set_title(f"Greedy Trajectory ({len(trajectory) - 1} steps)")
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
    run_task4_tests()

    env = SingleRobotWarehouseEnv()
    q_table, history = train_q_learning(env, num_episodes=1500, decay_episodes=1200, seed=7)
    greedy_res = evaluate_greedy_q(env, q_table)
    random_res = evaluate_random_policy(env, num_episodes=100, seed=7)

    # Optional investigation: zero exploration (epsilon=0 throughout) with seeds 7 and 42
    q_noexp_s7, hist_noexp_s7 = train_q_learning(
        env, num_episodes=1500, decay_episodes=1200, eps_start=0.0, eps_end=0.0, seed=7
    )
    eval_noexp_s7 = evaluate_greedy_q(env, q_noexp_s7)

    q_noexp_s42, hist_noexp_s42 = train_q_learning(
        env, num_episodes=1500, decay_episodes=1200, eps_start=0.0, eps_end=0.0, seed=42
    )
    eval_noexp_s42 = evaluate_greedy_q(env, q_noexp_s42)

    print("\n" + "=" * 72)
    print("TASK 5: TABULAR Q-LEARNING TRAINING, EVALUATION & RANDOM BASELINE")
    print("=" * 72)
    print(f"Training (1500 eps, seed=7, MA window=50):")
    print(f"  Mean return (last 50 eps) : {np.mean(history.episode_returns[-50:]):.3f}")
    print(f"  Success rate (last 50 eps): {np.mean(history.episode_successes[-50:]) * 100:.1f}%")
    print(f"  Total training successes  : {int(np.sum(history.episode_successes))}/1500")
    print(f"  Total training timeouts   : {int(np.sum(history.episode_timeouts))}/1500")
    print(f"  Total training invalid    : {int(np.sum(history.episode_invalid_moves))}")

    print("\nGreedy Q-Policy Evaluation (epsilon=0, no updates):")
    print(f"  Success     : {greedy_res['success']}")
    print(f"  Steps       : {greedy_res['steps']}")
    print(f"  Return      : {greedy_res['return']:.2f}")
    print(f"  Invalid     : {greedy_res['invalid_moves']}")
    print(f"  Actions     : {greedy_res['actions']}")
    print(f"  Trajectory  : {greedy_res['trajectory']}")
    print("\nGrid View:")
    print(render_grid_trajectory(greedy_res["trajectory"]))

    print("\nUniformly Random Policy Baseline (100 episodes):")
    print(
        f"  Goal reached: {random_res['success_count']}/100 ({random_res['success_rate']*100:.1f}%)\n"
        f"  Mean steps (if successful): {random_res['mean_steps_if_successful']}\n"
        f"  Timeouts    : {random_res['timeout_count']}/100 ({random_res['timeout_rate']*100:.1f}%)\n"
        f"  Invalid/ep  : {random_res['mean_invalid_moves']:.2f} (total {random_res['total_invalid_moves']})"
    )

    print("\nOptional Investigation (Zero Exploration eps=0):")
    print(
        f"  Seed 7  -> train successes={int(np.sum(hist_noexp_s7.episode_successes))}/1500, "
        f"greedy success={eval_noexp_s7['success']}, steps={eval_noexp_s7['steps']}"
    )
    print(
        f"  Seed 42 -> train successes={int(np.sum(hist_noexp_s42.episode_successes))}/1500, "
        f"greedy success={eval_noexp_s42['success']}, steps={eval_noexp_s42['steps']}"
    )

    # Extra start (0, 0) evaluation preview for Task 8
    extra_res = evaluate_greedy_q(env, q_table, start_pos=(0, 0))
    print(
        f"\nAdditional Start (0, 0) without retraining: "
        f"success={extra_res['success']}, steps={extra_res['steps']}, "
        f"invalid={extra_res['invalid_moves']}, path={extra_res['trajectory']}"
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, "plots", "part1_q_learning.png")
    plot_part1_results(history, greedy_res["trajectory"], plot_path, window=50)
    print(f"\nSaved Part I plot to: {plot_path}")


if __name__ == "__main__":
    main()
