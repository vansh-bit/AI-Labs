# Laboratory Report: Logical Planning (Revised)

**Course:** Artificial Intelligence (CS F407)  
**Laboratory Exercise:** Logical Reasoning for Planning (`planning_lab_revised.pdf`)  
**Core Warehouse & Prolog Script:** [`logical_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logical_planner.py)  
**Locked-Door Domain Script:** [`locked_door_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/locked_door_planner.py)  
**Prolog Knowledge Base:** [`planner.pl`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/planner.pl)  
**Interactive Notebook:** [`logical_planning_notebook.ipynb`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logical_planning_notebook.ipynb)

---

## 1. Overview & Theoretical Foundations

### 1.1 The Central Formulation: Logic + Search = Planning
A classical automated planning problem is formally characterized by a triple:
$$\mathcal{P} = \langle \mathcal{I}, \mathcal{A}, \mathcal{G} \rangle$$
where:
- $\mathcal{I}$ is the **Initial State** (a finite set of ground logical atoms representing facts true in the world).
- $\mathcal{A}$ is the set of **Action Schemas** defining permissible operations.
- $\mathcal{G}$ is the **Goal Condition** (a set of ground logical atoms that must hold for success).

The fundamental division of responsibilities in planning is:
$$\mathbf{Logic \text{ (Action Applicability \& State Progression)}} + \mathbf{Search \text{ (Path Finding over State Graph)}} = \mathbf{Planning}$$

- **The Logical Engine:** Evaluates whether an action is physically and legally applicable in a given state by testing logical entailment ($S \models \text{Preconditions}(a)$) and computes the exact state progression $S' = \text{Apply}(S, a) = (S \setminus \text{Del}(a)) \cup \text{Add}(a)$.
- **The Search Engine:** Explores alternative sequences of validly generated successor states (via Breadth-First Search) to find a shortest sequence reaching $S^* \models \mathcal{G}$.

---

## 2. Task 0: Warehouse Planning Problem Specification

### 2.1 Formal Description
We consider a warehouse environment with three linearly connected locations: $A \longleftrightarrow B \longleftrightarrow C$.

1. **Initial State ($\mathcal{I}$):**
   $$\mathcal{I} = \{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$$
2. **Goal State ($\mathcal{G}$):**
   $$\mathcal{G} = \{\text{At}(\text{Package}, C)\}$$
3. **Available Action Schemas ($\mathcal{A}$):**

| Action Schema | Positive Preconditions | Negative Preconditions | Positive Effects ($\text{Add}$) | Negative Effects ($\text{Del}$) |
| :--- | :--- | :--- | :--- | :--- |
| $\text{Move}(X, Y)$ | $\{\text{At}(\text{Robot}, X)\}$ | $\emptyset$ | $\{\text{At}(\text{Robot}, Y)\}$ | $\{\text{At}(\text{Robot}, X)\}$ |
| $\text{PickUp}(\text{Package}, X)$ | $\{\text{At}(\text{Robot}, X), \text{At}(\text{Package}, X)\}$ | $\{\text{Holding}(\text{Package})\}$ | $\{\text{Holding}(\text{Package})\}$ | $\{\text{At}(\text{Package}, X)\}$ |
| $\text{Drop}(\text{Package}, X)$ | $\{\text{At}(\text{Robot}, X), \text{Holding}(\text{Package})\}$ | $\emptyset$ | $\{\text{At}(\text{Package}, X)\}$ | $\{\text{Holding}(\text{Package})\}$ |

*Topological Connectivity:* $\text{Move}(X, Y)$ is defined only for adjacent pairs $(A, B), (B, A), (B, C), (C, B)$.

### 2.2 Task 0 Question: Action Applicability Analysis
- **$\text{PickUp}(\text{Package}, A)$:** Both required facts $\text{At}(\text{Robot}, A) \in \mathcal{I}$ and $\text{At}(\text{Package}, A) \in \mathcal{I}$ hold, and $\text{Holding}(\text{Package}) \notin \mathcal{I}$. Therefore $\mathcal{I} \models \text{Preconditions}(\text{PickUp}(P, A))$: **APPLICABLE**.
- **$\text{Drop}(\text{Package}, C)$:** Neither $\text{At}(\text{Robot}, C)$ nor $\text{Holding}(\text{Package})$ is in $\mathcal{I}$. Therefore $\mathcal{I} \not\models \text{Preconditions}(\text{Drop}(P, C))$: **INAPPLICABLE**.

---

## 3. Task 1: Manual Plan Construction (Warehouse Domain)

| Step ($t$) | Action Executed ($a_t$) | Resulting State ($S_t$) | Preconditions Checked |
| :---: | :--- | :--- | :--- |
| **0** | *(Initial)* | $S_0 = \{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$ | N/A |
| **1** | $\text{PickUp}(\text{Package}, A)$ | $S_1 = \{\text{At}(\text{Robot}, A), \text{Holding}(\text{Package})\}$ | $\text{At}(\text{Robot}, A) \in S_0 \land \text{At}(\text{Package}, A) \in S_0$ |
| **2** | $\text{Move}(A, B)$ | $S_2 = \{\text{At}(\text{Robot}, B), \text{Holding}(\text{Package})\}$ | $\text{At}(\text{Robot}, A) \in S_1$ |
| **3** | $\text{Move}(B, C)$ | $S_3 = \{\text{At}(\text{Robot}, C), \text{Holding}(\text{Package})\}$ | $\text{At}(\text{Robot}, B) \in S_2$ |
| **4** | $\text{Drop}(\text{Package}, C)$ | $S_4 = \{\text{At}(\text{Robot}, C), \text{At}(\text{Package}, C)\}$ | $\text{At}(\text{Robot}, C) \in S_3 \land \text{Holding}(\text{Package}) \in S_3$ |

**Goal Verification:** $\mathcal{G} = \{\text{At}(\text{Package}, C)\} \subseteq S_4$. Optimal plan length is **4 steps**.

---

## 4. Tasks 2 & 3: Python Planner, Validator & Warehouse Tests

### 4.1 LLM Prompt & Implementation Mapping
In [`logical_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logical_planner.py), the LLM-assisted specification was translated into:
- `Action` (`is_applicable`, `apply`): preconditions & effects (`S' = (S \ neg_effects) | pos_effects`).
- `PlanningProblem` (`is_goal_satisfied`, `solve_bfs`): BFS state-space search with `frozenset` cycle pruning.
- `validate_plan`: independent step-by-step precondition and goal checker reporting the first invalid step and unsatisfied preconditions.

### 4.2 Warehouse Test Results (Tests A, B, C)

| Test ID | Scenario | Expected Outcome | Observed Outcome (`logical_planner.py`) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Test A** | Solvable Warehouse | 4-step plan achieving `At(Package, C)` | `['PickUp(Package, A)', 'Move(A, B)', 'Move(B, C)', 'Drop(Package, C)']`, 6 nodes explored, `validate_plan` valid | **PASS** |
| **Test B** | Missing `PickUp` | Halt and report `No plan found` | `Plan Found?: False -> No plan found` | **PASS** |
| **Test C** | Irrelevant Actions / Robot-only move | Achieve `At(Package, C)`, reject `Move(A, B)->Move(B, C)` alone | Optimal 4-step plan with irrelevant actions; robot-only move without `PickUp` yields `goal_reached=False, BFS success=False` | **PASS** |

---

## 5. Task 4 & Task 5: Logic + Search and Independent Verification

### 5.1 The Planning Loop Workflow (Task 4)
Missing step in the diagram: **`Check action preconditions` $\downarrow$ `Identify applicable actions / Apply action` ($S \models \text{Preconditions}(a)$) $\downarrow$ `Generate successor state`**.

```mermaid
flowchart TD
    S["1. Current State (S)"] --> C["2. Check Action Preconditions: S |= Preconditions(a)"]
    C --> A["3. Select Applicable Action a"]
    A --> SUCC["4. Generate Successor State: S' = Apply(S, a)"]
    SUCC --> Q["5. Search Over Alternatives (BFS Queue)"]
    Q --> G{"6. Goal? (S' |= G)"}
    G -- "Yes" --> SOL["Return Shortest Plan"]
    G -- "No" --> S
```

### 5.2 Trusting Independent Execution Over LLM Explanations (Task 5)
We must trust **(b) the independently executed state transitions** over (a) the LLM's narrative explanation. An LLM generates fluent, plausible prose via statistical next-token prediction without actually verifying set membership, whereas `validate_plan` deterministically checks $S \models \text{Preconditions}(a)$ and computes exact state transitions.

---

## 6. Section 4: Locked-Door Navigation Domain (Tasks 6 & 7)

### 6.1 Problem Specification
Rooms $A \leftrightarrow B \leftrightarrow C$, where the passage $B \leftrightarrow C$ is initially locked. Propositions: `At(A)`, `At(B)`, `At(C)`, `KeyAt(A)`, `HasKey`, `Unlocked`.
- **Initial State:** $\mathcal{I} = \{\text{At}(A), \text{KeyAt}(A)\}$
- **Goal:** $\mathcal{G} = \{\text{At}(C)\}$
- **Actions:** `Move(A, B)`, `Move(B, A)`, `PickKey`, `Unlock`, `Move(B, C)`, `Move(C, B)`.

### 6.2 Task 6(a) & 6(b): Hand-Constructed Plan vs. BFS Execution
Reusing the exact `Action` and `PlanningProblem` classes in [`locked_door_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/locked_door_planner.py) (exploring 5 nodes) matches the 4-step hand-constructed shortest plan:

| Step ($t$) | Action | State After Action ($S_t$) |
| :---: | :--- | :--- |
| **0** | *(Initial)* | `['At(A)', 'KeyAt(A)']` |
| **1** | `PickKey` | `['At(A)', 'HasKey']` |
| **2** | `Move(A, B)` | `['At(B)', 'HasKey']` |
| **3** | `Unlock` | `['At(B)', 'HasKey', 'Unlocked']` |
| **4** | `Move(B, C)` | `['At(C)', 'HasKey', 'Unlocked']` |

### 6.3 Task 6(c): Removing `PickKey`
When `PickKey` is removed, `PlanningProblem.solve_bfs()` explores 2 states (`{At(A), KeyAt(A)}` and `{At(B), KeyAt(A)}`) and reports **`Plan Found?: False -> No plan found`**. Reaching `At(C)` requires `Move(B, C)` (needs `Unlocked`), which requires `Unlock` (needs `HasKey`), which can only be added by `PickKey`; thus $\mathcal{G}$ is unreachable.

### 6.4 Task 6(d): Validating `Move(A, B), Unlock, Move(B, C)`
Running `validate_plan` on `["Move(A, B)", "Unlock", "Move(B, C)"]`:
- Step 1 `Move(A, B)` succeeds, producing `S_1 = {'At(B)', 'KeyAt(A)'}`.
- **First invalid action:** Step 2 **`Unlock`**.
- **Unsatisfied precondition(s):** **`['HasKey']`** (`Unlock` requires `At(B)` and `HasKey`, but the robot left the key at $A$).

### 6.5 Task 7: Comparing LLM Candidate Plans with the Independent Validator

| Candidate Proposal | Valid? | Goal Reached? | Length (vs. BFS = 4) | Validator Output |
| :--- | :---: | :---: | :---: | :--- |
| **LLM Round 1** `['PickKey', 'Move(A, B)', 'Move(B, C)']` | `False` | `False` | `3` (Not optimal) | `Step 3 action 'Move(B, C)' invalid: unsatisfied preconditions ['Unlocked']` |
| **LLM Round 2** `['PickKey', 'Move(A, B)', 'Unlock', 'Move(B, A)', 'Move(A, B)', 'Move(B, C)']` | `True` | `True` | `6` (Suboptimal detour) | `Plan is valid and achieves the goal.` |
| **LLM Revised Final** `['PickKey', 'Move(A, B)', 'Unlock', 'Move(B, C)']` | `True` | `True` | `4` (**Optimal**) | `Plan is valid and achieves the goal.` |

**Think About It (Task 7):**
- *Does a plausible narrative guarantee preconditions are satisfied?* No—an LLM can describe "picking up the key and going through the door" smoothly while omitting `Unlock` or `PickKey` from the action list.
- *What can an independent state-transition checker establish that an LLM explanation cannot?* Exact step-by-step formal precondition entailment ($S_{t-1} \models \text{Pre}(a_t)$), exact state progression, and deterministic detection of the first invalid step or unmet goal proposition.

---

## 7. Section 6: Answers to Reflection Questions

1. **Value of specifying preconditions and effects early:** Separates domain semantics from code implementation so the LLM implements exact set checks instead of inventing assumptions.
2. **Error when omitting precondition checks:** Executing `Drop(Package, C)` at $S_0$ or `Unlock` without `HasKey` would falsely mark the goal as reached.
3. **"Looks reasonable" vs. valid plan:** `Move(A, B), Unlock, Move(B, C)` looks like a plausible path to room $C$, yet fails at Step 2 because `HasKey` is missing.
4. **LLM contribution:** Generated clean Python scaffolding (`Action`, `PlanningProblem`, `deque` BFS, and test harnesses).
5. **Independent verification:** Confirmed positive/negative preconditions, delete-before-add order, cycle pruning, goal subset inclusion, and step-by-step validation via `validate_plan`.
6. **Where logical reasoning is used:** Action applicability ($S \models \text{Preconditions}(a)$), state progression ($\text{Apply}(S, a)$), goal entailment ($S \models \mathcal{G}$), and Prolog Horn-clause deduction.
7. **Relationship to previous search modules:** Planning performs BFS over declarative propositional state sets whose graph edges are defined dynamically by logical preconditions, rather than static grid coordinates.

---

## 8. Section 8: Prolog as a Logical Verifier (Tasks 8–10)

### 8.1 Knowledge Base ([`planner.pl`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/planner.pl))
```prolog
% Task 8: Connected Locations & Movement Rule
connected(a, b).
connected(b, a).
connected(b, c).
connected(c, b).
can_move(X, Y) :- connected(X, Y).

% Task 9: Plan Step Verifier Rule
valid_move(X, Y) :- connected(X, Y).

% Task 10: Logical Implication Chain
wet_road.
slippery :- wet_road.
reduce_speed :- slippery.
```

### 8.2 Task 8 & Task 9 Results
- `?- can_move(a, b).` $\to$ **`True`** (unifies `{X/a, Y/b}` with fact `connected(a, b)`).
- `?- can_move(a, c).` $\to$ **`False`** (no direct edge fact `connected(a, c)` under Closed World Assumption).
- Rule relationship: `can_move(X, Y) :- connected(X, Y)` encodes $\forall X, Y \, (\text{Connected}(X, Y) \to \text{CanMove}(X, Y))$.
- **Task 9 Verification:** `valid_move(a, b)` $\to$ `True`, `valid_move(b, c)` $\to$ `True`, while direct jump `valid_move(a, c)` $\to$ **`False` [REJECTED]**.

### 8.3 Task 10: Logical Implication Chain
$$\text{wet\_road (Fact)} \implies \text{slippery (Rule)} \implies \text{reduce\_speed (Rule)} \implies \text{reduce\_speed (Conclusion)}$$

### 8.4 Section 8.2 Reflection Questions
1. **Fact vs. Rule:** A fact is an unconditional ground truth (`connected(a, b)`), whereas a rule is a conditional Horn clause whose head holds when all body subgoals hold.
2. **Prolog query vs. entailment:** Asking `?- Q` asks whether $Q$ is logically derivable from the facts and rules in the knowledge base ($\text{KB} \models Q$).
3. **Why verify Python plans with Prolog:** Separates search/generation (Python) from declarative constraint verification (Prolog) so domain bugs cannot hide behind planner bugs.
4. **Advantage with LLM outputs:** An independent symbolic verifier catches illegal transitions (such as `Move(a, c)`) before an LLM-proposed plan is trusted or executed.
