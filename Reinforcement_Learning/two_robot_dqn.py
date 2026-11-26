"""
Part III & Task 8: Two-Robot Joint DQN Controller and Cross-Controller Evaluation
Course: Artificial Intelligence (CS F407)
Reference: RL_lab_2026.pdf (Sections 7 & 8)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from q_learning_warehouse import (
    ACTION_DELTAS,
    ACTION_NAMES,
    GRID_SIZE,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    OBSTACLES,
    SingleRobotWarehouseEnv,
    evaluate_greedy_q,
    linear_epsilon,
    moving_average,
    pos_to_state,
    train_q_learning,
)
from dqn_warehouse import (
    QNetwork,
    ReplayBuffer,
    compute_td_loss,
    encode_one_hot_state,
    evaluate_greedy_dqn,
    select_dqn_action,
    set_global_seed,
    train_single_dqn,
)

JOINT_STATE_DIM = 2 * NUM_STATES   # 50
JOINT_ACTION_DIM = NUM_ACTIONS * NUM_ACTIONS  # 25

DEFAULT_START_A = (2, 0)
DEFAULT_GOAL_A = (2, 4)
DEFAULT_START_B = (2, 4)
DEFAULT_GOAL_B = (2, 0)


def encode_joint_action(a_a: int, a_b: int) -> int:
    """Encode joint action (a_A, a_B) as j = 5*a_A + a_B."""
    return NUM_ACTIONS * a_a + a_b


def decode_joint_action(j: int) -> Tuple[int, int]:
    """Decode joint action index j back to (a_A, a_B)."""
    return divmod(j, NUM_ACTIONS)


def encode_joint_state(pos_a: Tuple[int, int], pos_b: Tuple[int, int]) -> np.ndarray:
    """Concatenate two length-25 one-hot vectors into a length-50 float32 vector."""
    vec_a = encode_one_hot_state(pos_to_state(pos_a), NUM_STATES)
    vec_b = encode_one_hot_state(pos_to_state(pos_b), NUM_STATES)
    return np.concatenate([vec_a, vec_b]).astype(np.float32)


class TwoRobotWarehouseEnv:
    """5x5 two-room warehouse with simultaneous two-robot movement and collision detection."""

    def __init__(
        self,
        start_a: Tuple[int, int] = DEFAULT_START_A,
        goal_a: Tuple[int, int] = DEFAULT_GOAL_A,
        start_b: Tuple[int, int] = DEFAULT_START_B,
        goal_b: Tuple[int, int] = DEFAULT_GOAL_B,
        max_steps: int = MAX_STEPS,
    ) -> None:
        self.grid_size = GRID_SIZE
        self.obstacles = OBSTACLES
        self.default_start_a = start_a
        self.goal_a = goal_a
        self.default_start_b = start_b
        self.goal_b = goal_b
        self.max_steps = max_steps
        self.pos_a: Tuple[int, int] = start_a
        self.pos_b: Tuple[int, int] = start_b
        self.steps: int = 0

    def _in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def reset(
        self,
        start_a: Optional[Tuple[int, int]] = None,
        start_b: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Reset both robots to default or explicit free positions."""
        pa = self.default_start_a if start_a is None else start_a
        pb = self.default_start_b if start_b is None else start_b
        for pos in (pa, pb):
            if not self._in_bounds(pos) or pos in self.obstacles:
                raise ValueError(f"Invalid robot start position: {pos}")
        if pa == pb:
            raise ValueError(f"Robots cannot start on the same cell: {pa}")
        self.pos_a = pa
        self.pos_b = pb
        self.steps = 0
        return self.pos_a, self.pos_b

    def _propose_move(
        self, pos: Tuple[int, int], goal: Tuple[int, int], action: int
    ) -> Tuple[Tuple[int, int], int]:
        """Compute proposed position and invalid-move count (0 or 1) for one robot."""
        if pos == goal:
            # A robot already at its goal stays there regardless of requested action
            return pos, 0
        dr, dc = ACTION_DELTAS[action]
        candidate = (pos[0] + dr, pos[1] + dc)
        if action != 4 and (not self._in_bounds(candidate) or candidate in self.obstacles):
            return pos, 1
        return candidate, 0

    def step(
        self, joint_action: int
    ) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], float, bool, bool, Dict[str, object]]:
        """Execute one simultaneous joint step."""
        if not (0 <= joint_action < JOINT_ACTION_DIM):
            raise ValueError(f"Invalid joint action: {joint_action}")
        a_a, a_b = decode_joint_action(joint_action)

        old_a, old_b = self.pos_a, self.pos_b
        was_a_at_goal = (old_a == self.goal_a)
        was_b_at_goal = (old_b == self.goal_b)

        prop_a, inv_a = self._propose_move(old_a, self.goal_a, a_a)
        prop_b, inv_b = self._propose_move(old_b, self.goal_b, a_b)
        self.steps += 1

        same_cell_collision = (prop_a == prop_b)
        swap_collision = (prop_a == old_b and prop_b == old_a)
        collision = same_cell_collision or swap_collision

        if collision:
            # Retain old positions for reporting and terminate
            self.pos_a, self.pos_b = old_a, old_b
            reward = -10.0
            terminated = True
            truncated = False
            b_invalid = inv_a + inv_b
            k_new_goals = 0
            both_at_goal = 0
        else:
            self.pos_a, self.pos_b = prop_a, prop_b
            b_invalid = inv_a + inv_b
            k_new_goals = int((not was_a_at_goal) and (prop_a == self.goal_a)) + int(
                (not was_b_at_goal) and (prop_b == self.goal_b)
            )
            both_at_goal = int((prop_a == self.goal_a) and (prop_b == self.goal_b))
            reward = -0.1 - float(b_invalid) + 5.0 * k_new_goals + 5.0 * both_at_goal
            terminated = (both_at_goal == 1)
            truncated = (not terminated) and (self.steps >= self.max_steps)

        info = {
            "pos_a": self.pos_a,
            "pos_b": self.pos_b,
            "collision": collision,
            "same_cell_collision": same_cell_collision,
            "swap_collision": swap_collision,
            "invalid_moves": b_invalid,
            "newly_at_goal": k_new_goals,
            "both_at_goal": bool(both_at_goal),
            "steps": self.steps,
        }
        return (self.pos_a, self.pos_b), reward, terminated, truncated, info

    def inspect_joint_step(
        self,
        pos_a: Tuple[int, int],
        pos_b: Tuple[int, int],
        act_a_name: str,
        act_b_name: str,
    ) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], float, bool, bool, Dict[str, object]]:
        """Test mode for one simultaneous joint transition from explicit positions."""
        self.reset(start_a=pos_a, start_b=pos_b)
        a_a = ACTION_NAMES.index(act_a_name.lower())
        a_b = ACTION_NAMES.index(act_b_name.lower())
        return self.step(encode_joint_action(a_a, a_b))


def run_task7_env_tests() -> None:
    """Validate simultaneous movement, same-cell/swap collisions, following, and goal staying."""
    print("=" * 72)
    print("TASK 7 PRE-TRAINING TESTS: TWO-ROBOT MOVEMENT & COLLISION RULES")
    print("=" * 72)

    env = TwoRobotWarehouseEnv()

    # 4 table cases from PDF page 10
    cases = [
        ((2, 1), (2, 3), "right", "left", (2, 1), (2, 3), -10.0, True, True, "Same-cell collision at (2,2)"),
        ((2, 1), (2, 2), "right", "left", (2, 1), (2, 2), -10.0, True, True, "Swap collision"),
        ((2, 1), (2, 2), "right", "right", (2, 2), (2, 3), -0.1, False, False, "Valid following"),
        ((2, 1), (2, 2), "up", "wait", (1, 1), (2, 2), -0.1, False, False, "Valid independent moves"),
    ]
    for pa, pb, aa, ab, exp_a, exp_b, exp_r, exp_term, exp_col, desc in cases:
        (na, nb), rew, term, trunc, info = env.inspect_joint_step(pa, pb, aa, ab)
        assert (na, nb) == (exp_a, exp_b), f"{desc}: got {(na, nb)}"
        assert np.isclose(rew, exp_r), f"{desc}: got reward {rew}"
        assert term == exp_term and info["collision"] == exp_col
        assert not trunc
        print(
            f"  [PASS] {desc:<30} | ({pa},{pb}) + ({aa},{ab}) -> "
            f"({na},{nb}), r={rew:>5.1f}, term={term}, col={info['collision']}"
        )

    # Goal-staying tests: A already at goal (2, 4), requests out-of-bounds 'right'
    (na, nb), rew, term, _, info = env.inspect_joint_step((2, 4), (2, 2), "right", "wait")
    assert (na, nb) == ((2, 4), (2, 2)) and np.isclose(rew, -0.1) and (not term) and info["newly_at_goal"] == 0
    print(
        f"  [PASS] {'Goal staying (no repeat reward)':<30} | ((2,4),(2,2)) + (right,wait) -> "
        f"({na},{nb}), r={rew:>5.1f}, term={term}, col={info['collision']}"
    )

    # A already at goal (2, 4), B moves from (2, 1) to goal (2, 0)
    (na, nb), rew, term, _, info = env.inspect_joint_step((2, 4), (2, 1), "up", "left")
    assert (na, nb) == ((2, 4), (2, 0)) and np.isclose(rew, 9.9) and term and info["newly_at_goal"] == 1
    print(
        f"  [PASS] {'Second robot completes task':<30} | ((2,4),(2,1)) + (up,left) -> "
        f"({na},{nb}), r={rew:>5.1f}, term={term}, col={info['collision']}"
    )

    # Collision into a robot waiting at its goal
    (na, nb), rew, term, _, info = env.inspect_joint_step((2, 3), (2, 4), "right", "wait")
    assert (na, nb) == ((2, 3), (2, 4)) and np.isclose(rew, -10.0) and term and info["collision"]
    print(
        f"  [PASS] {'Collide into goal-occupant':<30} | ((2,3),(2,4)) + (right,wait) -> "
        f"({na},{nb}), r={rew:>5.1f}, term={term}, col={info['collision']}"
    )

    # 40-step truncation test
    env.reset()
    wait_joint = encode_joint_action(4, 4)
    term_f, trunc_f = False, False
    for _ in range(MAX_STEPS):
        _, _, term_f, trunc_f, _ = env.step(wait_joint)
    assert (not term_f) and trunc_f and env.steps == MAX_STEPS
    print(f"  [PASS] {'40-step joint truncation':<30} | steps={env.steps}, term={term_f}, trunc={trunc_f}")


@dataclass
class TwoRobotTrainingHistory:
    episode_returns: List[float]
    episode_successes: List[float]
    episode_collisions: List[float]
    episode_timeouts: List[float]
    episode_invalid_moves: List[int]
    episode_lengths: List[int]
    losses: List[float]


def train_two_robot_dqn(
    env: TwoRobotWarehouseEnv,
    total_steps: int = 60_000,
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
) -> Tuple[QNetwork, TwoRobotTrainingHistory]:
    """Train two-robot joint DQN controller reusing Task 6 DQN architecture and algorithm."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    online_net = QNetwork(JOINT_STATE_DIM, JOINT_ACTION_DIM)
    target_net = QNetwork(JOINT_STATE_DIM, JOINT_ACTION_DIM)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(online_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=replay_capacity)

    decay_steps = int(total_steps * decay_fraction)

    ep_returns: List[float] = []
    ep_successes: List[float] = []
    ep_collisions: List[float] = []
    ep_timeouts: List[float] = []
    ep_invalids: List[int] = []
    ep_lengths: List[int] = []
    losses: List[float] = []

    pos_a, pos_b = env.reset()
    state_vec = encode_joint_state(pos_a, pos_b)
    cur_ret = 0.0
    cur_invalid = 0
    optimizer_updates = 0

    for step in range(total_steps):
        eps = linear_epsilon(step, decay_steps, eps_start, eps_end)
        joint_action = select_dqn_action(
            online_net, state_vec, eps, JOINT_ACTION_DIM, rng, deterministic=False
        )
        (next_a, next_b), reward, terminated, truncated, info = env.step(joint_action)
        next_state_vec = encode_joint_state(next_a, next_b)

        replay.push(state_vec, joint_action, reward, next_state_vec, terminated)
        cur_ret += reward
        cur_invalid += int(info["invalid_moves"])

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
            ep_collisions.append(1.0 if info["collision"] else 0.0)
            ep_successes.append(1.0 if info["both_at_goal"] else 0.0)
            ep_timeouts.append(1.0 if truncated else 0.0)
            ep_invalids.append(cur_invalid)
            ep_lengths.append(env.steps)

            pos_a, pos_b = env.reset()
            state_vec = encode_joint_state(pos_a, pos_b)
            cur_ret = 0.0
            cur_invalid = 0
        else:
            state_vec = next_state_vec

    history = TwoRobotTrainingHistory(
        episode_returns=ep_returns,
        episode_successes=ep_successes,
        episode_collisions=ep_collisions,
        episode_timeouts=ep_timeouts,
        episode_invalid_moves=ep_invalids,
        episode_lengths=ep_lengths,
        losses=losses,
    )
    return online_net, history


def evaluate_greedy_two_robot(
    env: TwoRobotWarehouseEnv,
    online_net: QNetwork,
    start_a: Optional[Tuple[int, int]] = None,
    start_b: Optional[Tuple[int, int]] = None,
) -> Dict[str, object]:
    """Evaluate trained two-robot DQN deterministically (epsilon=0, no updates)."""
    online_net.eval()
    rng = np.random.default_rng(0)
    pos_a, pos_b = env.reset(start_a=start_a, start_b=start_b)

    rows: List[Dict[str, object]] = [
        {"step": 0, "pos_a": pos_a, "pos_b": pos_b, "action_a": "-", "action_b": "-", "reward": 0.0}
    ]
    traj_a: List[Tuple[int, int]] = [pos_a]
    traj_b: List[Tuple[int, int]] = [pos_b]
    total_return = 0.0
    total_invalid = 0
    terminated = False
    truncated = False
    collision = False
    both_at_goal = False

    while not (terminated or truncated):
        state_vec = encode_joint_state(pos_a, pos_b)
        joint_action = select_dqn_action(
            online_net, state_vec, 0.0, JOINT_ACTION_DIM, rng, deterministic=True
        )
        a_a, a_b = decode_joint_action(joint_action)
        (next_a, next_b), reward, terminated, truncated, info = env.step(joint_action)

        total_return += reward
        total_invalid += int(info["invalid_moves"])
        collision = bool(info["collision"])
        both_at_goal = bool(info["both_at_goal"])

        rows.append(
            {
                "step": env.steps,
                "pos_a": next_a,
                "pos_b": next_b,
                "action_a": ACTION_NAMES[a_a],
                "action_b": ACTION_NAMES[a_b],
                "reward": reward,
            }
        )
        traj_a.append(next_a)
        traj_b.append(next_b)
        pos_a, pos_b = next_a, next_b

    return {
        "success": both_at_goal,
        "collision": collision,
        "timeout": truncated,
        "steps": env.steps,
        "return": total_return,
        "invalid_moves": total_invalid,
        "traj_a": traj_a,
        "traj_b": traj_b,
        "step_table": rows,
    }


def plot_part3_results(
    history: TwoRobotTrainingHistory,
    eval_res: Dict[str, object],
    save_path: str,
    window: int = 50,
) -> None:
    """Plot two-robot training curves and time-labeled joint trajectories."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ret_arr = np.asarray(history.episode_returns, dtype=np.float64)
    suc_arr = np.asarray(history.episode_successes, dtype=np.float64)
    col_arr = np.asarray(history.episode_collisions, dtype=np.float64)

    if len(ret_arr) >= window:
        x_ma = np.arange(window, len(ret_arr) + 1)
        axes[0].plot(ret_arr, color="#fdd0a2", alpha=0.3, label="Episode Return")
        axes[0].plot(x_ma, moving_average(ret_arr, window), color="#d94801", linewidth=2, label=f"{window}-ep MA Return")
    else:
        axes[0].plot(ret_arr, color="#d94801", label="Episode Return")
    axes[0].set_title(f"Two-Robot DQN: Return ({len(ret_arr)} eps)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if len(suc_arr) >= window:
        x_ma = np.arange(window, len(suc_arr) + 1)
        axes[1].plot(x_ma, moving_average(suc_arr, window) * 100.0, color="#238b45", linewidth=2, label="Success %")
        axes[1].plot(x_ma, moving_average(col_arr, window) * 100.0, color="#cb181d", linewidth=2, label="Collision %")
    axes[1].set_title(f"Two-Robot Outcomes ({window}-ep Moving Avg)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # Trajectory plot with time step labels (offset slightly so simultaneous positions stay legible)
    ax_g = axes[2]
    grid_img = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in OBSTACLES:
        grid_img[r, c] = 1.0
    ax_g.imshow(grid_img, cmap="Greys", vmin=0, vmax=1.2)
    for x in range(GRID_SIZE + 1):
        ax_g.axhline(x - 0.5, color="black", linewidth=0.8)
        ax_g.axvline(x - 0.5, color="black", linewidth=0.8)

    traj_a: List[Tuple[int, int]] = eval_res["traj_a"]
    traj_b: List[Tuple[int, int]] = eval_res["traj_b"]

    ya = [p[0] - 0.12 for p in traj_a]
    xa = [p[1] - 0.12 for p in traj_a]
    yb = [p[0] + 0.12 for p in traj_b]
    xb = [p[1] + 0.12 for p in traj_b]

    ax_g.plot(xa, ya, "-o", color="#1f77b4", linewidth=2, markersize=6, label="Robot A (2,0)->(2,4)")
    ax_g.plot(xb, yb, "-s", color="#e6550d", linewidth=2, markersize=6, label="Robot B (2,4)->(2,0)")

    # Annotate time labels along trajectories (deduplicating repeated goal stays)
    seen_a = set()
    for t, (r, c) in enumerate(traj_a):
        key = (r, c)
        if key not in seen_a or t == len(traj_a) - 1:
            ax_g.text(c - 0.25, r - 0.22, f"A{t}", color="#08519c", fontsize=7.5, fontweight="bold")
            seen_a.add(key)
    seen_b = set()
    for t, (r, c) in enumerate(traj_b):
        key = (r, c)
        if key not in seen_b or t == len(traj_b) - 1:
            ax_g.text(c + 0.08, r + 0.30, f"B{t}", color="#a63603", fontsize=7.5, fontweight="bold")
            seen_b.add(key)

    outcome_tag = "Success" if eval_res["success"] else ("Collision" if eval_res["collision"] else "Timeout")
    ax_g.set_title(f"Two-Robot Greedy Rollout ({outcome_tag}, {eval_res['steps']} steps)")
    ax_g.set_xticks(range(GRID_SIZE))
    ax_g.set_yticks(range(GRID_SIZE))
    ax_g.set_xlabel("Column")
    ax_g.set_ylabel("Row")
    ax_g.legend(loc="upper right", fontsize=7.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def print_step_table(rows: List[Dict[str, object]]) -> None:
    """Print step-by-step greedy joint trajectory table."""
    print("  Step | Robot A Action | Robot A Pos | Robot B Action | Robot B Pos | Reward")
    print("  -----+----------------+-------------+----------------+-------------+-------")
    for row in rows:
        print(
            f"  {row['step']:>4} | {row['action_a']:<14} | {str(row['pos_a']):<11} | "
            f"{row['action_b']:<14} | {str(row['pos_b']):<11} | {row['reward']:>6.1f}"
        )


def main() -> None:
    run_task7_env_tests()

    two_env = TwoRobotWarehouseEnv()
    print("\n" + "=" * 72)
    print("TASK 7: TWO-ROBOT DQN TRAINING (60,000 steps, seed=7)")
    print("=" * 72)
    net_s7, hist_s7 = train_two_robot_dqn(two_env, total_steps=60_000, seed=7)
    eval_s7 = evaluate_greedy_two_robot(two_env, net_s7)

    print(f"Episodes completed: {len(hist_s7.episode_returns)}, Optimizer updates: {len(hist_s7.losses)}")
    print(
        f"Last 50 training eps -> mean return={np.mean(hist_s7.episode_returns[-50:]):.2f}, "
        f"success={np.mean(hist_s7.episode_successes[-50:])*100:.1f}%, "
        f"collision={np.mean(hist_s7.episode_collisions[-50:])*100:.1f}%, "
        f"timeout={np.mean(hist_s7.episode_timeouts[-50:])*100:.1f}%"
    )
    print(
        f"Greedy eval (seed=7, 60k) -> success={eval_s7['success']}, collision={eval_s7['collision']}, "
        f"timeout={eval_s7['timeout']}, steps={eval_s7['steps']}, invalid={eval_s7['invalid_moves']}, "
        f"return={eval_s7['return']:.2f}"
    )
    print_step_table(eval_s7["step_table"])

    best_net = net_s7
    best_hist = hist_s7
    best_eval = eval_s7
    best_label = "60,000 steps, seed=7"

    if not eval_s7["success"]:
        print("\nSeed 7 (60k) did not succeed on greedy evaluation; testing seed=42 (60k) and seed=7 (100k)...")
        net_s42, hist_s42 = train_two_robot_dqn(two_env, total_steps=60_000, seed=42)
        eval_s42 = evaluate_greedy_two_robot(two_env, net_s42)
        print(
            f"Greedy eval (seed=42, 60k) -> success={eval_s42['success']}, collision={eval_s42['collision']}, "
            f"timeout={eval_s42['timeout']}, steps={eval_s42['steps']}, invalid={eval_s42['invalid_moves']}, "
            f"return={eval_s42['return']:.2f}"
        )
        if eval_s42["success"]:
            best_net, best_hist, best_eval, best_label = net_s42, hist_s42, eval_s42, "60,000 steps, seed=42"
            print_step_table(eval_s42["step_table"])
        else:
            net_100k, hist_100k = train_two_robot_dqn(two_env, total_steps=100_000, seed=7)
            eval_100k = evaluate_greedy_two_robot(two_env, net_100k)
            print(
                f"Greedy eval (seed=7, 100k) -> success={eval_100k['success']}, collision={eval_100k['collision']}, "
                f"timeout={eval_100k['timeout']}, steps={eval_100k['steps']}, invalid={eval_100k['invalid_moves']}, "
                f"return={eval_100k['return']:.2f}"
            )
            if eval_100k["success"]:
                best_net, best_hist, best_eval, best_label = net_100k, hist_100k, eval_100k, "100,000 steps, seed=7"
                print_step_table(eval_100k["step_table"])

    plot_path = os.path.join(SCRIPT_DIR, "plots", "part3_two_robot_dqn.png")
    plot_part3_results(best_hist, best_eval, plot_path, window=50)
    print(f"\nSaved Part III plot ({best_label}) to: {plot_path}")

    # Task 8: Cross-controller comparison & additional start tests
    print("\n" + "=" * 72)
    print("TASK 8: CROSS-CONTROLLER SUMMARY & ADDITIONAL START EVALUATION")
    print("=" * 72)
    single_env = SingleRobotWarehouseEnv()
    q_table, _ = train_q_learning(single_env, num_episodes=1500, decay_episodes=1200, seed=7)
    q_def = evaluate_greedy_q(single_env, q_table)
    q_extra = evaluate_greedy_q(single_env, q_table, start_pos=(0, 0))

    dqn_single_net, _ = train_single_dqn(single_env, total_steps=12_000, seed=7)
    dqn_def = evaluate_greedy_dqn(single_env, dqn_single_net)
    dqn_extra = evaluate_greedy_dqn(single_env, dqn_single_net, start_pos=(0, 0))

    two_extra = evaluate_greedy_two_robot(two_env, best_net, start_a=(0, 0), start_b=(4, 4))

    print("Default-Start Greedy Summary:")
    print(f"  Q-table (1 robot)   | budget=1,500 eps (seed 7) | success={q_def['success']} | steps={q_def['steps']} | invalid={q_def['invalid_moves']}")
    print(f"  DQN (1 robot)       | budget=12,000 steps (seed 7) | success={dqn_def['success']} | steps={dqn_def['steps']} | invalid={dqn_def['invalid_moves']}")
    print(
        f"  DQN (2 robots)      | budget={best_label} | success={best_eval['success']} | "
        f"collision={best_eval['collision']} | timeout={best_eval['timeout']} | "
        f"steps={best_eval['steps']} | invalid={best_eval['invalid_moves']}"
    )

    print("\nAdditional Start Tests (No Retraining):")
    print(
        f"  Q-table (1 robot) from (0,0)       -> success={q_extra['success']}, "
        f"steps={q_extra['steps']}, invalid={q_extra['invalid_moves']}, path={q_extra['trajectory']}"
    )
    print(
        f"  DQN (1 robot)     from (0,0)       -> success={dqn_extra['success']}, "
        f"steps={dqn_extra['steps']}, invalid={dqn_extra['invalid_moves']}, path={dqn_extra['trajectory']}"
    )
    print(
        f"  DQN (2 robots)    from (0,0),(4,4) -> success={two_extra['success']}, "
        f"collision={two_extra['collision']}, timeout={two_extra['timeout']}, "
        f"steps={two_extra['steps']}, invalid={two_extra['invalid_moves']}"
    )


if __name__ == "__main__":
    main()
