# Laboratory Exercise: Logical Reasoning for Planning (Extended)

**Course:** Artificial Intelligence (CS F407)  
**Deliverable:** Laboratory Submission Report  
**Specification:** [`logic_planning_extended.pdf`](file:///Users/vanshsharma/Documents/AI%20Labs/lab7_planning/logic_planning_extended.pdf)  
**Implementation:** [`planning_agent.py`](file:///Users/vanshsharma/Documents/AI%20Labs/lab7_planning/planning_agent.py)

---

## 1. Planning Problem Specifications (Submission Item 1)

A classical planning problem is specified as a triple:
$$\mathcal{P} = (I, A, G)$$
where $I$ is the initial state, $A$ is the set of deterministic STRIPS operators (preconditions and effects), and $G$ is the goal condition.

### 1.1 Domain 1: Warehouse Package Transport
- **Topology:** Connected rooms $A \leftrightarrow B$ and $B \leftrightarrow C$.
- **Initial State ($I$):** $\{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$
- **Goal ($G$):** $\{\text{At}(\text{Package}, C)\}$
- **Operators:**
  - `Move(X, Y)`: Preconditions $\{\text{At}(\text{Robot}, X)\}$; delete $\text{At}(\text{Robot}, X)$, add $\text{At}(\text{Robot}, Y)$.
  - `PickUp(Package, L)`: Preconditions $\{\text{At}(\text{Robot}, L), \text{At}(\text{Package}, L)\}$; delete $\text{At}(\text{Package}, L)$, add $\text{Holding}(\text{Package})$.
  - `Drop(Package, L)`: Preconditions $\{\text{At}(\text{Robot}, L), \text{Holding}(\text{Package})\}$; delete $\text{Holding}(\text{Package})$, add $\text{At}(\text{Package}, L)$.

### 1.2 Domain 2: Locked-Door Navigation
- **Rooms:** $A, B, C$, with the passage $B \leftrightarrow C$ initially locked.
- **Initial State ($I$):** $\{\text{At}(A), \text{KeyAt}(A)\}$
- **Goal ($G$):** $\{\text{At}(C)\}$
- **Operators:**

| Action | Preconditions | Effects |
| :--- | :--- | :--- |
| `Move(A, B)` | $\text{At}(A)$ | delete $\text{At}(A)$; add $\text{At}(B)$ |
| `Move(B, A)` | $\text{At}(B)$ | delete $\text{At}(B)$; add $\text{At}(A)$ |
| `PickKey` | $\text{At}(A), \text{KeyAt}(A)$ | delete $\text{KeyAt}(A)$; add $\text{HasKey}$ |
| `Unlock` | $\text{At}(B), \text{HasKey}$ | add $\text{Unlocked}$ |
| `Move(B, C)` | $\text{At}(B), \text{Unlocked}$ | delete $\text{At}(B)$; add $\text{At}(C)$ |
| `Move(C, B)` | $\text{At}(C), \text{Unlocked}$ | delete $\text{At}(C)$; add $\text{At}(B)$ |

---

## 2. Manually Constructed Plans (Submission Item 2)

### 2.1 Domain 1: Warehouse Package Transport

| Step | Action | State Reached | Notes |
| :---: | :--- | :--- | :--- |
| **$S_0$** | *Initial* | $\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)$ | Robot and package start at $A$ |
| **$S_1$** | `PickUp(Package, A)` | $\text{At}(\text{Robot}, A), \text{Holding}(\text{Package})$ | Package picked up |
| **$S_2$** | `Move(A, B)` | $\text{At}(\text{Robot}, B), \text{Holding}(\text{Package})$ | Robot moves to $B$ |
| **$S_3$** | `Move(B, C)` | $\text{At}(\text{Robot}, C), \text{Holding}(\text{Package})$ | Robot reaches $C$ |
| **$S_4$** | `Drop(Package, C)` | $\text{At}(\text{Robot}, C), \text{At}(\text{Package}, C)$ | Package delivered; $G \subseteq S_4$ |

*Shortest length:* **4 steps**.

### 2.2 Domain 2: Locked-Door Navigation

| Step | Action | State Reached | Notes |
| :---: | :--- | :--- | :--- |
| **$S_0$** | *Initial* | $\text{At}(A), \text{KeyAt}(A)$ | Robot and key in room $A$ |
| **$S_1$** | `PickKey` | $\text{At}(A), \text{HasKey}$ | Key collected |
| **$S_2$** | `Move(A, B)` | $\text{At}(B), \text{HasKey}$ | Robot moves to room $B$ |
| **$S_3$** | `Unlock` | $\text{At}(B), \text{HasKey}, \text{Unlocked}$ | Passage $B \leftrightarrow C$ unlocked |
| **$S_4$** | `Move(B, C)` | $\text{At}(C), \text{HasKey}, \text{Unlocked}$ | Robot enters $C$; $G \subseteq S_4$ |

*Shortest length:* **4 steps**.

---

## 3. LLM Prompts Used (Submission Item 3)

### 3.1 Planner Generation Prompt (Task 2)
```text
I want to implement a simple planning agent in Python.
Represent a state as a set of logical propositions.
Each action should contain:
- a name;
- positive preconditions;
- negative preconditions;
- positive effects;
- negative effects.
An action is applicable if all of its preconditions are satisfied by the current state.
When an action is applied:
1. remove its negative effects from the state;
2. add its positive effects to the state.
Use breadth-first search to find a sequence of actions that achieves a specified goal.
The program should also:
- detect when no plan exists;
- print the resulting sequence of actions;
- print the states reached after each action.
Explain the implementation and identify any assumptions you make.
Run the generated program on the warehouse problem.
```

### 3.2 Locked-Door Comparison Prompt (Task 7)
```text
Propose a plan for the locked-door navigation problem.
Initial state: {At(A), KeyAt(A)}
Goal: {At(C)}
Permitted actions: Move(A, B), Move(B, A), PickKey, Unlock, Move(B, C), Move(C, B).
Action preconditions and effects:
- Move(A, B): pre {At(A)}, del {At(A)}, add {At(B)}
- Move(B, A): pre {At(B)}, del {At(B)}, add {At(A)}
- PickKey: pre {At(A), KeyAt(A)}, del {KeyAt(A)}, add {HasKey}
- Unlock: pre {At(B), HasKey}, add {Unlocked}
- Move(B, C): pre {At(B), Unlocked}, del {At(B)}, add {At(C)}
- Move(C, B): pre {At(C), Unlocked}, del {At(C)}, add {At(B)}
Request: Provide only the ordered sequence of permitted actions.
```

---

## 4. Program Architecture (Submission Item 4)
[`planning_agent.py`](file:///Users/vanshsharma/Documents/AI%20Labs/lab7_planning/planning_agent.py) organizes the planner into four components:
1. **`Action`:** Stores `req_pos`, `req_neg`, `add_eff`, and `del_eff`; checks `is_applicable(state)` via `req_pos <= state` and `req_neg.isdisjoint(state)`, and applies `(state - del_eff) | add_eff`.
2. **`PlanningProblem`:** Encapsulates $(I, G, A)$ and evaluates goal satisfaction via `goal_state.issubset(state)`.
3. **`bfs_planner`:** Level-order BFS using `collections.deque` and a `frozenset` explored set so the first goal state reached yields a minimum-length plan.
4. **`validate_plan`:** Simulates any candidate sequence step-by-step, returning the failing action and missing preconditions whenever an operator is inapplicable or the goal is unmet.

---

## 5. Empirical Test Results (Submission Item 5)

| Test Case | Domain | Setup | Goal | Found? | Outcome | Valid? |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **Test A** | Warehouse | $I=\{\text{At}(R,A), \text{At}(P,A)\}$ | $\text{At}(P,C)$ | **Yes** | `['PickUp(Package, A)', 'Move(A, B)', 'Move(B, C)', 'Drop(Package, C)']` | **Pass** |
| **Test B** | Warehouse | `PickUp` removed | $\text{At}(P,C)$ | **No** | `No plan found` | **Pass** |
| **Test C** | Warehouse | Redundant moves possible | $\text{At}(P,C)$ | **Yes** | Picks up package and reaches `At(Package, C)` in 4 steps; robot-only `Move(A,B)->Move(B,C)` rejected (`Goal Not Reached`, missing `['At(Package, C)']`) | **Pass** |
| **Task 6(b)** | Locked Door | $I=\{\text{At}(A), \text{KeyAt}(A)\}$ | $\text{At}(C)$ | **Yes** | `['PickKey', 'Move(A, B)', 'Unlock', 'Move(B, C)']` | **Pass** |
| **Task 6(c)** | Locked Door | `PickKey` removed | $\text{At}(C)$ | **No** | `No plan found` | **Pass** |
| **Task 6(d)** | Locked Door | `['Move(A, B)', 'Unlock', 'Move(B, C)']` | $\text{At}(C)$ | **No** | First invalid: `Unlock` (missing `['HasKey']`) | **Pass** |

---

## 6. Answers to "Think About It" Questions (Submission Item 6)
- **Task 0 (Initial Applicability):** `PickUp(Package, A)` is applicable (`At(Robot, A)` and `At(Package, A)` are in $I$), whereas `Drop(Package, C)` is inapplicable (`At(Robot, C)` and `Holding(Package)` are absent).
- **Task 0 Think About It:** An operator is only usable when $S \models \text{Preconditions}(a)$, never merely because it appears in the action list.
- **Task 2 Code Mapping:** Preconditions $\to$ `Action.is_applicable()`; Effects $\to$ `Action.apply()`; Goal $\to$ `PlanningProblem.is_goal()`; BFS $\to$ `frontier = deque(...)` in `bfs_planner()`.
- **Task 4 Flowchart:** `Current state -> Check action preconditions -> Determine applicable actions -> Generate successor state -> Search over alternatives -> Goal?`. *Logic determines what is possible; search determines what to try.*
- **Task 5 Think About It:** Independently executed state transitions are deterministic and formally sound, whereas an LLM's prose explanation can hallucinate satisfaction of unmet preconditions.
- **Task 7 Think About It:** A plausible narrative cannot guarantee precondition satisfaction; an independent state-transition checker verifies exact literal membership step-by-step.

---

## 7. Reflection Questions (Submission Item 7 & Section 6)
1. **Why specify preconditions and effects first?** Formal STRIPS definitions constrain the LLM to build a general logical engine instead of brittle, hardcoded scripts.
2. **Example error if preconditions are omitted:** Executing `Unlock` at $B$ without `HasKey`, or `Drop(Package, C)` without holding the package.
3. **Why a "reasonable-looking" plan can still be invalid:** Intuitive sequences often overlook prerequisite state changes (like picking up the key before unlocking the door).
4. **LLM's contribution:** Rapidly produced clean Python boilerplate for `Action`, `PlanningProblem`, and `deque`-based BFS.
5. **Independent checks required:** Verified `frozenset` state hashing, delete-before-add ordering, subset goal checks, and finite termination on unsolvable inputs.
6. **Where logical reasoning is used:** Checking $S \models \text{Preconditions}(a)$ and computing successor states $S' = \text{Apply}(S, a)$.
7. **Relation to search modules:** Planning runs graph search over dynamically generated propositional states rather than static grid coordinates.

---

## 8. Locked-Door Evaluation & LLM Comparison (Submission Item 8)

### 8.1 Task 6(c): Removing `PickKey`
Without `PickKey`, only $\{\text{At}(A), \text{KeyAt}(A)\}$ and $\{\text{At}(B), \text{KeyAt}(A)\}$ are reachable. `HasKey` is never true, so `Unlock` and `Move(B, C)` remain permanently blocked and BFS returns `No plan found`.

### 8.2 Task 6(d): Validating `['Move(A, B)', 'Unlock', 'Move(B, C)']`
- Step 1 `Move(A, B)` reaches $\{\text{At}(B), \text{KeyAt}(A)\}$.
- Step 2 `Unlock` **fails** with unsatisfied precondition **`['HasKey']`**.

### 8.3 Task 7: LLM Plan Validation & Revision
1. **Initial Proposal:** `['Move(A, B)', 'Unlock', 'Move(B, C)']` $\to$ **Invalid** (`Unlock` requires `['HasKey']`).
2. **Suboptimal Detour Check:** `['PickKey', 'Move(A, B)', 'Unlock', 'Move(B, A)', 'Move(A, B)', 'Move(B, C)']` $\to$ **Valid**, length `6` (not optimal vs. BFS length `4`).
3. **Revised Proposal (after validator feedback):** `['PickKey', 'Move(A, B)', 'Unlock', 'Move(B, C)']` $\to$ **Valid**, matching the optimal 4-step BFS plan.

---

## 9. Prolog Independent Verification (Tasks 8–10 & Section 8.2)
See [`planner.pl`](file:///Users/vanshsharma/Documents/AI%20Labs/lab7_planning/planner.pl):
- `?- can_move(a, b).` $\to$ `true` (direct fact `connected(a, b)`).
- `?- can_move(a, c).` $\to$ `false` (no fact `connected(a, c)` under Closed World Assumption).
- `can_move(From, To) :- connected(From, To)` encodes $\forall x, y\, (\text{Connected}(x, y) \to \text{CanMove}(x, y))$.
- `?- valid_move(a, b).` and `?- valid_move(b, c).` succeed; `?- valid_move(a, c).` fails.
- **Task 10:** $\text{wet\_road (Fact)} \implies \text{slippery (Rule)} \implies \text{reduce\_speed (Rule)} \implies \text{reduce\_speed (Conclusion)}$.
- **Section 8.2 Reflections:** Facts assert unconditional truths while rules are conditional Horn clauses; a query tests entailment ($\text{KB} \models Q$); Prolog decouples declarative verification from procedural Python search and catches illegal LLM-proposed transitions before execution.
