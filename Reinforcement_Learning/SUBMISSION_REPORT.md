# Laboratory Report: Reinforcement Learning and Deep RL

**Course:** Artificial Intelligence (CS F407)  
**Laboratory Exercise:** Reinforcement Learning and Deep RL (`RL_lab_2026.pdf`)  
**Part I Script (Tabular Q-Learning):** [`q_learning_warehouse.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/q_learning_warehouse.py)  
**Part II Script (Single-Robot DQN):** [`dqn_warehouse.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/dqn_warehouse.py)  
**Part III Script (Two-Robot DQN & Task 8):** [`two_robot_dqn.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/two_robot_dqn.py)  
**Interactive Notebook:** [`rl_notebook.ipynb`](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/rl_notebook.ipynb)

### Reproducibility Environment
- **Python:** `3.12.7`
- **NumPy:** `1.26.4`
- **Matplotlib:** `3.9.2`
- **PyTorch:** `2.9.0` (CPU)
- **Primary Random Seed:** `7` (with additional zero-exploration comparison seed `42`)
- **Discount Factor:** $\gamma = 0.95$, **Episode Cutoff:** $40$ steps

---

## 1. Single-Robot MDP and Agent Design (Tasks 1 & 2)

### 1.1 MDP Formulation (Task 1)

| Component | Specification |
| :--- | :--- |
| **State ($S$)** | Current robot cell $(r, c)$ on the $5 \times 5$ grid with $r, c \in \{0, 1, 2, 3, 4\}$ excluding obstacles $\{(0,2),(1,2),(3,2),(4,2)\}$ ($21$ reachable free cells, indexed in a $25$-row table via $5r + c$). |
| **Actions ($A$)** | $A = \{0:\text{up}, 1:\text{down}, 2:\text{left}, 3:\text{right}, 4:\text{wait}\}$, with coordinate deltas $(-1,0),(+1,0),(0,-1),(0,+1),(0,0)$. |
| **Transition rule ($p$)** | Deterministic: applying $(dr, dc)$ moves $(r,c) \to (r+dr, c+dc)$ if in bounds ($0 \le r', c' \le 4$) and not an obstacle; otherwise the robot stays at $(r, c)$. `wait` keeps the robot at $(r, c)$. |
| **Reward ($R$)** | Mutually exclusive: $+10$ on reaching $G=(2,4)$; $-1$ on attempting an obstacle or boundary move; $-0.1$ for any other valid move (including `wait`). |
| **Initial state ($s_0$)** | $S = (2, 0)$. |
| **Terminal outcome** | Reaching $G = (2, 4)$ is **true termination** (`terminated = True`). Reaching $40$ steps without reaching $G$ is **truncation** (`truncated = True`), which stops rollout collection without suppressing TD bootstrapping. |

### 1.2 Task 1 Conceptual Questions
- **(a) Information necessary to specify the state:** The robot's current grid coordinates $(r, c)$ (equivalently its flat index $5r + c$).
- **(b) Why current position is sufficient when map and goal are fixed:** The transition probabilities and rewards depend only on the current cell $(r, c)$ and the chosen action, because wall/obstacle locations and the goal $(2,4)$ never change during an experiment (satisfying the Markov property).
- **(c) Is the transition rule deterministic?** Yes. Given $(r, c)$ and action $a$, the next position $(r', c')$ is uniquely determined with probability $1$.
- **(d) Shortest valid route from $S$ to $G$:** $(2,0) \to (2,1) \to (2,2) \to (2,3) \to (2,4)$ (`right`, `right`, `right`, `right`), taking **4 steps**.
- **(e) Is finding that route by search the same as learning action values from experience?** No. Graph search (like BFS/$A^*$) inspects an explicit transition model/map offline to compute a path without interaction. Q-learning has no prior path planner; it discovers transition outcomes and rewards through trial-and-error rollouts and iteratively estimates expected discounted returns $Q(s, a)$ from observed transitions.

### 1.3 Agent Design Plan (Task 2)
1. **Grid & position representation:** $5 \times 5$ coordinates $(r, c)$ with obstacle set $\{(0,2),(1,2),(3,2),(4,2)\}$; flat state index `5*r + c` in $\{0,\dots,24\}$.
2. **`reset` and `step`:** `reset(start_pos=None)` places the robot at $(2,0)$ (or an explicit valid cell for tests) and resets `steps = 0`; `step(action)` advances `steps`, resolves boundary/obstacle collisions, computes the mutually exclusive reward, and returns `(next_state, reward, terminated, truncated, info)`.
3. **Q-table indexing:** `np.zeros((25, 5), dtype=np.float64)` indexed as `q_table[5*r + c, action]`.
4. **Epsilon-greedy action selection:** With probability $\varepsilon$, select uniformly from $\{0,1,2,3,4\}$; otherwise pick among `argmax` actions with random tie-breaking during training and fixed lowest-index tie-breaking (`np.argmax`) during deterministic evaluation.
5. **Terminal flag in TD target:** `target = reward` only if `terminated` is `True`; if `terminated` is `False` (including when `truncated` is `True`), `target = reward + gamma * max(q_table[next_state])` using the pre-reset `next_state`.
6. **Episode stopping:** Stop when `terminated or truncated` (goal reached or `steps == 40`).
7. **Training vs evaluation:** Training decays $\varepsilon$ linearly from $1.0 \to 0.05$ over $1{,}200$ of $1{,}500$ episodes and updates `q_table`; evaluation fixes $\varepsilon = 0$, disables updates, and logs episode return, success, $\varepsilon$, final greedy trajectory/length, invalid moves, and timeouts.

---

## 2. Important LLM Prompts and Engineering Corrections

| Stage | Prompt / Specification Summary | Verification & Corrections Enforced |
| :--- | :--- | :--- |
| **Part I (Q-learning)** | Build NumPy tabular Q-learning on the $5 \times 5$ two-room grid with $\alpha=0.2, \gamma=0.95$, seed $7$, $1{,}500$ episodes, linear $\varepsilon$ decay $1.0 \to 0.05$ over $1{,}200$ episodes, $40$-step cutoff, separate `terminated`/`truncated` flags, and standalone test mode. | Verified that `step()` returns `next_state` before `reset()` is called, that `q_learning_update()` bootstraps when `truncated=True` (`terminated=False`), and that `greedy_action_deterministic()` uses deterministic tie-breaking while training breaks ties randomly. |
| **Part II (Single DQN)** | Replace Q-table with PyTorch `25 -> 64 (ReLU) -> 64 (ReLU) -> 5 (linear)` MLP, replay buffer ($20{,}000$), batch $64$, warmup $500$, update every $4$ steps, target sync every $250$ updates, Adam `lr=1e-3`, $12{,}000$ steps, $80\%$ $\varepsilon$ decay. | Enforced `gather(1, actions.unsqueeze(1))` for recorded-action $Q_\theta(s,a)$, `torch.no_grad()` around `target_net(next_states)` so gradients never flow into `target_net`, and `dones = terminated` (not `terminated or truncated`). |
| **Part III (Two-Robot DQN)** | Extend DQN to $50$-dim concatenated one-hot state and $25$-dim joint action ($j = 5a_A + a_B$), simultaneous move checks (same-cell & swap), goal-staying rule, team reward $r = -10$ on collision else $-0.1 - b + 5k + 5I$, $60{,}000$ steps. | Verified that a robot already at its goal stays regardless of requested action and contributes $b=0$ (no invalid-move penalty or repeated $+5$ arrival reward), and that collisions retain old positions and set `terminated=True`. |

---

## 3. Environment and TD-Update Test Results (Tasks 4, 6, 7)

### 3.1 Task 4: Single-Robot Environment & Synthetic TD Update Tests

All 5 specified environment tests, the 40-step truncation test, and all 3 synthetic TD-update checks passed before training:

| Test Case | Input / Setup | Expected | Observed (`q_learning_warehouse.py`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| Boundary move | `pos=(0,0), action=up` | Stay `(0,0)`, $r=-1.0$, `term=False` | `next=(0,0), r=-1.0, term=False, trunc=False` | PASS |
| Obstacle move | `pos=(1,1), action=right` | Stay `(1,1)`, $r=-1.0$, `term=False` | `next=(1,1), r=-1.0, term=False, trunc=False` | PASS |
| Valid move | `pos=(2,1), action=right` | Move `(2,2)`, $r=-0.1$, `term=False` | `next=(2,2), r=-0.1, term=False, trunc=False` | PASS |
| Wait action | `pos=(2,1), action=wait` | Stay `(2,1)`, $r=-0.1$, `term=False` | `next=(2,1), r=-0.1, term=False, trunc=False` | PASS |
| Goal arrival | `pos=(2,3), action=right` | Reach `(2,4)`, $r=+10.0$, `term=True` | `next=(2,4), r=10.0, term=True, trunc=False` | PASS |
| Cutoff rollout | 40 consecutive `wait` steps | Stop at 40, `term=False, trunc=True` | `steps=40, term=False, trunc=True` | PASS |
| Synthetic non-terminal | $Q=0.4, r=1, \max Q'=2$ | $y=2.9$, $Q_{\text{new}}=0.9$ | `target=2.9000, Q_new=0.9000` | PASS |
| Synthetic terminal | $Q=0.4, r=5$, `terminated=True` | $y=5.0$, $Q_{\text{new}}=1.32$ | `target=5.0000, Q_new=1.3200` | PASS |
| Synthetic truncated | $Q=0.4, r=1, \max Q'=2$, `trunc=True` | Bootstraps: $y=2.9$, $Q_{\text{new}}=0.9$ | `target=2.9000, Q_new=0.9000` | PASS |

**Which synthetic case ignores the next-state value?** Only the **truly terminal** case ($r=5$, `terminated=True`) ignores $\max_{a'} Q(s', a')$; the truncated case (`terminated=False, truncated=True`) still bootstraps.

#### Concept-to-Code Mapping (`q_learning_warehouse.py`)

| Concept | Function / Line Range |
| :--- | :--- |
| State and action representation | `ACTION_NAMES`, `ACTION_DELTAS`, `pos_to_state`, `state_to_pos` (`L27–L46`) |
| Reward and termination | `SingleRobotWarehouseEnv.step` (`L79–L116`) |
| Epsilon-greedy action choice | `epsilon_greedy_action` (`L131–L143`) |
| TD target and Q-table update | `q_learning_update` (`L151–L170`) |
| Training and greedy evaluation | `train_q_learning` (`L196–L253`), `evaluate_greedy_q` (`L256–L292`) |

### 3.2 Task 6: Single-Robot DQN Loss & Gradient Isolation Tests
Testing `compute_td_loss` (`dqn_warehouse.py`, `L109–L133`) on a synthetic 3-transition batch `[non-terminal (r=1, max_next=2), terminal (r=5), truncated (r=1, max_next=2, done=0)]`:
- **Computed TD targets:** `[2.9, 5.0, 2.9]` (exact match to hand calculation).
- **Action-selection verification:** `online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)` matched `[-0.0963, 0.02, 0.1347]` and produced MSE loss `13.808464` matching manual `(q_sel - targets).pow(2).mean()`.
- **Gradient check:** After `loss.backward()`, `online_net` parameters received gradients while every parameter in `target_net` had `.grad is None`.

#### Concept-to-Code Mapping (`dqn_warehouse.py`)

| Concept | Function / Line Range |
| :--- | :--- |
| Replay buffer | `ReplayBuffer` (`L76–L106`) |
| Batch sampling | `ReplayBuffer.sample` (`L95–L106`) |
| TD target & recorded-action `gather` | `compute_td_loss` (`L109–L133`) |
| Optimizer step | `train_single_dqn` (`L291–L298`) |
| Target-network synchronization | `train_single_dqn` (`L254–L256`, `L300–L301`) |

### 3.3 Task 7: Two-Robot Pre-Training Movement & Collision Tests

| Old $(p_A, p_B)$ | Actions $(a_A, a_B)$ | Predicted Outcome | Observed (`two_robot_dqn.py`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| `(2,1), (2,3)` | `right, left` | Same-cell collision at `(2,2)`; stay `(2,1),(2,3)`, $r=-10$, `term=True` | `((2,1),(2,3)), r=-10.0, term=True, col=True` | PASS |
| `(2,1), (2,2)` | `right, left` | Swap collision; stay `(2,1),(2,2)`, $r=-10$, `term=True` | `((2,1),(2,2)), r=-10.0, term=True, col=True` | PASS |
| `(2,1), (2,2)` | `right, right` | Valid following into vacated cell; `((2,2),(2,3)), r=-0.1, term=False` | `((2,2),(2,3)), r=-0.1, term=False, col=False` | PASS |
| `(2,1), (2,2)` | `up, wait` | Valid moves; `((1,1),(2,2)), r=-0.1, term=False` | `((1,1),(2,2)), r=-0.1, term=False, col=False` | PASS |
| `(2,4), (2,2)` | `right, wait` | Goal staying (A stays at `(2,4)`, $b=0, k=0$); $r=-0.1$, `term=False` | `((2,4),(2,2)), r=-0.1, term=False, col=False` | PASS |
| `(2,4), (2,1)` | `up, left` | A stays at `(2,4)`, B reaches `(2,0)` ($k=1, I=1$); $r=+9.9$, `term=True` | `((2,4),(2,0)), r=9.9, term=True, col=False` | PASS |
| `(2,3), (2,4)` | `right, wait` | Collision into waiting goal occupant; stay, $r=-10$, `term=True` | `((2,3),(2,4)), r=-10.0, term=True, col=True` | PASS |
| `(2,0), (2,4)` | 40x `(wait, wait)` | 40-step joint truncation; `term=False, trunc=True` | `steps=40, term=False, trunc=True` | PASS |

---

## 4. Single-Robot Training Results, Plots & Comparisons (Tasks 5 & 6)

### 4.1 Tabular Q-Learning vs. Random Baseline (Task 5)

Training ran for **1,500 episodes** (seed `7`, $\alpha=0.2$, $\gamma=0.95$, $\varepsilon: 1.0 \to 0.05$ over 1,200 episodes), achieving **1,334/1,500** total training successes (last 50-episode moving average: **100.0%** success rate, mean return **9.656**).

| Measure | Random Policy (100 runs, seed 7) | Greedy Q-Policy (default start) |
| :--- | :--- | :--- |
| **Goal reached** | `18 / 100` (`18.0%`) | `Yes` (`1 / 1`, `100%`) |
| **Steps to goal, if successful** | `26.94` (mean over 18 runs) | `4` (matches optimal Task 1 shortest route) |
| **Timeouts** | `82 / 100` (`82.0%`) | `0` |
| **Invalid moves** | `9.86` per episode (`986` total) | `0` |

**Greedy Q-Policy Trajectory (Return = `9.70`):**  
`[(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]` (`right -> right -> right -> right`, 4 steps, matching the optimal shortest route from Task 1).

![Part I Q-Learning Training and Greedy Trajectory](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/plots/part1_q_learning.png)

#### Task 5 Questions & Optional Investigation
- **(a) Why might the training curve remain noisy after a good route is learned?** Because $\varepsilon$-greedy training maintains a floor of $\varepsilon = 0.05$ (and higher $\varepsilon$ before episode 1,200), so the robot still takes random exploratory actions $5\%$ of the time—occasionally bumping into obstacles ($-1$) or taking detours ($-0.1$).
- **(b) Does a high training return necessarily imply a good greedy policy?** Not always. An agent could achieve moderately high returns with exploratory luck or learn an inaccurate tie-broken action on a state visited infrequently, whereas greedy evaluation ($\varepsilon = 0$) tests the deterministic policy without exploration noise. Conversely, noisy exploration returns can understate an already-optimal greedy policy.
- **(c) Difference between $\alpha$ and $\varepsilon$:** $\alpha \in (0, 1]$ is the **learning rate** (step size) controlling how strongly a newly observed TD target shifts an existing $Q(s, a)$ estimate; $\varepsilon \in [0, 1]$ is the **exploration probability** controlling how often the behavior policy picks a random action instead of the current greedy action.
- **Optional Investigation ($\varepsilon = 0$ throughout):** With `eps_start = eps_end = 0.0`, tabular Q-learning still succeeded on **1,497/1,500** episodes (seed `7`) and **1,496/1,500** episodes (seed `42`), finding the optimal **4-step** greedy path in both cases. Why did zero exploration not fail? Because the Q-table was initialized optimistically at `0.0` while non-goal actions incur negative rewards (`-0.1` or `-1.0`). Whenever an action lowers $Q(s,a)$ below `0`, untried actions remain at `0.0` and are automatically selected next via greedy choice and random tie-breaking, inducing systematic exploration without $\varepsilon$.

### 4.2 Single-Robot DQN Results (Task 6)

Training ran for **12,000 environment steps** (seed `7`, completing **1,357 episodes** and **2,876 optimizer updates**, $\varepsilon: 1.0 \to 0.05$ over 9,600 steps):
- **Last 50 training episodes:** mean return **`9.664`**, success rate **`100.0%`**.
- **Greedy evaluation ($\varepsilon=0$, no updates):** `Success=True`, **`4` steps**, return **`9.70`**, **`0` invalid moves**.
- **Trajectory:** `[(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]` — **identical** to the tabular Q-learning greedy route.

![Part II Single-Robot DQN Training and Greedy Trajectory](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/plots/part2_dqn_single.png)

---

## 5. Two-Robot Joint DQN Controller (Part III / Task 7)

### 5.1 Design Questions (Before Prompting)
- **(a) Why observing only A's position is insufficient:** Whether a move by A causes a collision or requires waiting depends on B's position $p_B$. Without $p_B$, the environment is non-Markovian from the controller's perspective and cannot coordinate doorway yield behavior.
- **(b) State representation:** Concatenate two length-25 one-hot vectors for $p_A$ and $p_B$ into a **50-dimensional** binary float vector.
- **(c) Joint action count:** $5 \times 5 = \mathbf{25}$ joint actions, encoded by $j = 5 a_A + a_B$ and decoded via `a_A, a_B = divmod(j, 5)`.
- **(d) Example collision-free route:** A moves directly `(2,0)->(2,1)->(2,2)->(2,3)->(2,4)` while B yields off the central corridor to `(3,4)` (or `(1,4)`), waits for A to clear the doorway, and then proceeds `(3,3)->(2,3)->(2,2)->(2,1)->(2,0)`.
- **(e) Where yielding is needed:** Near the single-cell doorway `(2,2)` (e.g., at `(2,3)`/`(3,4)` or `(2,1)`/`(3,0)`), because both robots cannot occupy or swap across `(2,2)` simultaneously.

### 5.2 Training & Learned Greedy Joint Rollout (60,000 steps, seed 7)
Training completed **2,181 episodes** (**14,876 optimizer updates**), reaching **96.0% success**, **2.0% collision**, **2.0% timeout**, and mean return **13.16** over the last 50 training episodes. On deterministic greedy evaluation ($\varepsilon = 0$), the learned policy succeeded in **8 joint steps** with **0 collisions**, **0 invalid moves**, and return **`14.20`**:

| Step | Robot A Action | Robot A Pos | Robot B Action | Robot B Pos | Step Reward |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **0** | — | `(2, 0)` | — | `(2, 4)` | `0.0` |
| **1** | `right` | `(2, 1)` | `down` | `(3, 4)` | `-0.1` |
| **2** | `right` | `(2, 2)` | `wait` | `(3, 4)` | `-0.1` |
| **3** | `right` | `(2, 3)` | `wait` | `(3, 4)` | `-0.1` |
| **4** | `right` | `(2, 4)` *(goal)* | `left` | `(3, 3)` | `+4.9` |
| **5** | `right` *(stays)* | `(2, 4)` | `up` | `(2, 3)` | `-0.1` |
| **6** | `down` *(stays)* | `(2, 4)` | `left` | `(2, 2)` | `-0.1` |
| **7** | `down` *(stays)* | `(2, 4)` | `left` | `(2, 1)` | `-0.1` |
| **8** | `right` *(stays)* | `(2, 4)` | `left` | `(2, 0)` *(goal)* | `+9.9` |

![Part III Two-Robot DQN Training and Time-Labeled Trajectories](file:///Users/vanshsharma/Documents/AI%20Labs/Reinforcement_Learning/plots/part3_two_robot_dqn.png)

### 5.3 Task 7 Post-Training Questions
- **(a) Which robot entered the passage first?** **Robot A** entered `(2, 2)` first at Step 2.
- **(b) Where did the other robot yield?** **Robot B** stepped aside to **`(3, 4)`** at Step 1 and waited there during Steps 2–3 while Robot A traversed `(2, 2) -> (2, 3) -> (2, 4)`.
- **(c) Is avoiding collisions sufficient to count as success?** No. Two robots that `wait` forever avoid collisions (`-10`) but incur timeouts and fail the delivery task; success requires **both** robots reaching their own goals within 40 steps.
- **(d) Joint-action output size for three robots:** $5^3 = \mathbf{125}$ joint actions (exponential growth $5^N$ in the number of robots $N$).

---

## 6. Evaluation, Additional Starts, and Reflection (Task 8)

### 6.1 Summary Comparison Across All Three Controllers (Greedy Evaluation)

| Measure | Q-table, one robot | DQN, one robot | DQN, two robots |
| :--- | :--- | :--- | :--- |
| **Budget and seed** | `1,500 episodes`, seed `7` | `12,000 steps` (`1,357 eps`), seed `7` | `60,000 steps` (`2,181 eps`), seed `7` |
| **Success / collision / timeout** | `Success` (`1/1`, N/A, `0`) | `Success` (`1/1`, N/A, `0`) | `Success` (`1/1`, `0` col, `0` timeout) |
| **Steps, if successful** | `4` | `4` | `8` |
| **Invalid moves** | `0` | `0` | `0` |

### 6.2 Additional Start Evaluation (Without Retraining)

| Controller | Unseen Start | Outcome | Steps | Invalid Moves | Trajectory / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Q-table (1 robot)** | `(0, 0)` | Success | `6` | `0` | `[(0,0), (1,0), (2,0), (2,1), (2,2), (2,3), (2,4)]` |
| **DQN (1 robot)** | `(0, 0)` | Success | `6` | `0` | `[(0,0), (0,1), (1,1), (2,1), (2,2), (2,3), (2,4)]` |
| **DQN (2 robots)** | `A=(0,0), B=(4,4)` | Success | `14` | `2` | Both reach goals with `0` collisions, though `2` invalid wall/obstacle probes occur along the unseen detour. |

**Why unseen starts may or may not work:** Every training episode started from the fixed default state (`(2,0)` or `(2,0),(2,4)`), so off-corridor cells were visited **only** through random exploration early in training when $\varepsilon$ was high. Here, all three controllers generalized well enough to solve the unseen start (`6` optimal steps for single-robot; `14` steps with `2` invalid moves for two-robot), because early exploration covered corners `(0,0)` and `(4,4)`—yet the `2` invalid moves on the two-robot unseen start illustrate that states visited less often during training have noisier Q-estimates.

### 6.3 Reflection on the LLM's Contribution
1. **Parts specified before requesting code:** Full MDP state/action/transition/reward definitions, 40-step truncation vs. true termination rule, Q-table indexing ($5r+c$), DQN architecture (`25->64->64->5` and `50->64->64->25`), replay/target hyperparameters, and simultaneous collision/goal-staying rules.
2. **Did the LLM change any rewards, stopping rules, or algorithm details?** No—all specifications were preserved verbatim and cross-checked with unit assertions before training.
3. **Errors revealed by tests (what unit tests guard against):** Separating environment tests and synthetic TD-loss tests explicitly verified that truncation bootstraps ($d_i=0$), `gather` indexes the recorded action, `torch.no_grad()` blocks target-network gradients, and goal-staying robots neither earn repeated `+5` rewards nor incur invalid-move penalties.
4. **Replay buffer & target network usage:** Yes—`ReplayBuffer` (`capacity=20,000`, `batch_size=64`) and `target_net` (`load_state_dict` every `250` optimizer updates) were both implemented and exercised.
5. **Generated functions understood independently:** `SingleRobotWarehouseEnv.step`, `q_learning_update`, `compute_td_loss`, `TwoRobotWarehouseEnv.step`, and `evaluate_greedy_two_robot`.
6. **Key engineering checks & evidence:** Running the Task 4, Task 6, and Task 7 pre-training test suites (`[PASS]` across all 17 assertions) before any long training run confirmed exact numeric alignment with hand calculations.

### 6.4 Optional: Connection to RLHF (Section 8.1)
1. **Human feedback provided:** Pairwise preference labels $y \in \{A \succ B, B \succ A\}$ indicating which recorded trajectory better avoids close encounters or unnecessary waiting.
2. **What a learned reward model predicts:** A scalar preference score / estimated reward $\hat{r}_\phi(s, a)$ (or trajectory return) trained (e.g., via Bradley–Terry cross-entropy loss) so preferred trajectories receive higher cumulative predicted reward than dispreferred ones.
3. **How an RL agent uses it:** The RL algorithm optimizes its policy/Q-values using $\hat{r}_\phi$ in place of (or combined with) the hand-crafted reward signal.
4. **Why editing the hand-written collision penalty is NOT training a reward model:** Manually changing `-10` to `-20` tunes a hard-coded reward parameter by hand; it fits no function approximator to human preference comparisons and cannot capture nuanced preferences (like yielding politely vs. rushing) that were never explicitly coded.
