# Logical Reasoning for Planning — Laboratory Report

**Course:** Artificial Intelligence (CS F407)  
**Specification:** [`logic_lab_ex.pdf`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logic_lab_ex.pdf)  
**Implementation:** [`logic_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logic_planner.py)

---

## 1. Problem Formulation
- **Initial State ($I$):** $\{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$
- **Goal Condition ($G$):** $\{\text{At}(\text{Package}, C)\}$
- **Available Operators ($A$):**
  - `Move(X, Y)` for connected edges $(A,B), (B,A), (B,C), (C,B)$
  - `PickUp(Package, L)` for $L \in \{A, B, C\}$
  - `Drop(Package, L)` for $L \in \{A, B, C\}$

**Representative Operator Specifications:**
- `PickUp(Package, A)`:
  - **Preconditions:** $\{\text{At}(\text{Robot}, A), \text{At}(\text{Package}, A)\}$ (and $\neg \text{Holding}(\text{Package})$)
  - **Effects:** add $\text{Holding}(\text{Package})$, delete $\text{At}(\text{Package}, A)$
- `Drop(Package, C)`:
  - **Preconditions:** $\{\text{At}(\text{Robot}, C), \text{Holding}(\text{Package})\}$
  - **Effects:** add $\text{At}(\text{Package}, C)$, delete $\text{Holding}(\text{Package})$

---

## 2. Hand-Constructed Plan
1. **`PickUp(Package, A)`** $\to S_1 = \{\text{At}(\text{Robot}, A), \text{Holding}(\text{Package})\}$
2. **`Move(A, B)`** $\to S_2 = \{\text{At}(\text{Robot}, B), \text{Holding}(\text{Package})\}$
3. **`Move(B, C)`** $\to S_3 = \{\text{At}(\text{Robot}, C), \text{Holding}(\text{Package})\}$
4. **`Drop(Package, C)`** $\to S_4 = \{\text{At}(\text{Robot}, C), \text{At}(\text{Package}, C)\}$

Since $G \subseteq S_4$, the 4-step plan is valid and minimal.

---

## 3. Prompt Used with the LLM
> *"I want to implement a simple planning agent in Python. Represent a state as a set of logical propositions. Each action should contain: a name, positive preconditions, negative preconditions, positive effects, and negative effects. An action is applicable if all of its preconditions are satisfied by the current state. When an action is applied: 1. remove its negative effects from the state; 2. add its positive effects to the state. Use breadth-first search to find a sequence of actions that achieves a specified goal. The program should also detect when no plan exists, print the resulting sequence of actions, and print the states reached after each action. Run the generated program on the warehouse problem."*

---

## 4. Python Implementation
See [`logic_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logic_planner.py) and [`logic_planner_notebook.ipynb`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logic_planner_notebook.ipynb).

---

## 5. Test Results
- **Test A (Solvable Problem):**
  - **Initial State:** `{'At(Robot, A)', 'At(Package, A)'}`
  - **Goal:** `{'At(Package, C)'}`
  - **Outcome:** Found `['PickUp(Package, A)', 'Move(A, B)', 'Move(B, C)', 'Drop(Package, C)']`, verified step-by-step via `verify_plan`:
    - `S0`: `['At(Package, A)', 'At(Robot, A)']`
    - `S1`: `['At(Robot, A)', 'Holding(Package)']`
    - `S2`: `['At(Robot, B)', 'Holding(Package)']`
    - `S3`: `['At(Robot, C)', 'Holding(Package)']`
    - `S4`: `['At(Package, C)', 'At(Robot, C)']`
- **Test B (Impossible Problem — `PickUp` removed):**
  - **Outcome:** `No plan found` (BFS exhausts reachable states without fabricating actions).
- **Test C (Irrelevant Actions / Robot-Only Goal):**
  - **Goal:** `{'At(Robot, C)'}`
  - **Outcome:** Found `['Move(A, B)', 'Move(B, C)']`, leaving `At(Package, A)` in the final state since the goal does not require moving the package.

---

## 6. Answers to In-Text & "Think About It" Questions
**Task 0 (Initial Applicability):**
- `PickUp(Package, A)` is **applicable** because both `At(Robot, A)` and `At(Package, A)` hold in $I$.
- `Drop(Package, C)` is **not applicable** because neither `At(Robot, C)` nor `Holding(Package)` holds in $I$.

**Task 2 (Locating Concepts in Code):**
- **Preconditions:** Checked in `Action.is_applicable()` via `pos_pre.issubset(state)` and `neg_pre.isdisjoint(state)`.
- **Effects:** Applied in `Action.apply()` via `(set(state) - self.neg_eff) | self.pos_eff`.
- **Goal:** Checked in `run_planner()` via `if goal_props.issubset(curr_state):`.
- **BFS:** Implemented with `collections.deque` (`popleft()`) and a `seen_states` `frozenset` set.

**Task 4 (Logic and Search Flow):**
```text
Current state
       ↓
Check action preconditions
       ↓
Select applicable actions
       ↓
Generate successor state
       ↓
Search over alternatives
       ↓
     Goal?
```
Logical reasoning defines legal transitions and state updates; search explores valid sequences to reach the goal.

**Tasks 5 & 7 (Independent Execution vs. LLM Explanation):**
Always trust independently executed state transitions over an LLM's prose explanation, because deterministic code execution enforces formal set rules whereas an LLM can produce plausible text while skipping violated preconditions.

---

## 7. Reflection Questions
1. **Why specify preconditions and effects before prompting?** Formal definitions anchor the LLM to general STRIPS mechanics instead of hardcoded, domain-specific workarounds.
2. **Example error if preconditions were skipped:** Executing `Drop(Package, C)` immediately at $S_0$ would assert `At(Package, C)` without picking up or transporting the package.
3. **Why a "reasonable-looking" plan can be invalid:** `[PickUp(Package, A), Move(A, C), Drop(Package, C)]` looks direct, yet fails because there is no direct `A -> C` connection.
4. **LLM's contribution:** Generated the `Action` class structure, `deque` BFS loop, and `frozenset` visited tracking boilerplate.
5. **What had to be verified independently:** Strict precondition checking, delete-before-add update order, and safe termination with `No plan found` on impossible cases.
6. **Where logical reasoning is used:** In `Action.is_applicable()` (precondition entailment) and `Action.apply()` (state progression).
7. **Relation to search modules:** Planning performs graph search over dynamically generated propositional state sets rather than a fixed coordinate map.
