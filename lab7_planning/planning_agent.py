"""
Logical Reasoning for Planning (Extended)
Course: CS F407 - Artificial Intelligence

Includes:
1. Propositional STRIPS operator model and Breadth-First Search (BFS) planner.
2. Independent step-by-step plan validator reporting unsatisfied preconditions.
3. Domain 1: Warehouse Package Transport (Tests A, B, C).
4. Domain 2: Locked-Door Navigation (Tasks 6(b), 6(c), 6(d), and Task 7).
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple


class Action:
    """STRIPS planning operator with positive/negative preconditions and effects."""

    def __init__(
        self,
        name: str,
        req_pos: Set[str],
        req_neg: Optional[Set[str]] = None,
        add_eff: Optional[Set[str]] = None,
        del_eff: Optional[Set[str]] = None,
    ):
        self.name = name
        self.req_pos = set(req_pos) if req_pos else set()
        self.req_neg = set(req_neg) if req_neg else set()
        self.add_eff = set(add_eff) if add_eff else set()
        self.del_eff = set(del_eff) if del_eff else set()

    def is_applicable(self, state: Set[str]) -> bool:
        """Check S |= Preconditions(a): all positive preconditions present, negative absent."""
        return self.req_pos.issubset(state) and self.req_neg.isdisjoint(state)

    def apply(self, state: Set[str]) -> Set[str]:
        """Apply operator transition: (S \\ del_eff) U add_eff."""
        return (state - self.del_eff) | self.add_eff

    def __repr__(self) -> str:
        return self.name


class PlanningProblem:
    """Container for initial state I, goal propositions G, and available actions A."""

    def __init__(self, initial_state: Set[str], goal_state: Set[str], actions: List[Action]):
        self.initial_state = set(initial_state)
        self.goal_state = set(goal_state)
        self.actions = actions

    def is_goal(self, state: Set[str]) -> bool:
        return self.goal_state.issubset(state)


def bfs_planner(problem: PlanningProblem) -> Tuple[Optional[List[str]], Optional[List[Set[str]]]]:
    """
    Find a minimum-length valid action sequence from I to G via Breadth-First Search.
    Returns (action_names, state_trace) or (None, None) when unreachable.
    """
    start_frozen = frozenset(problem.initial_state)
    if problem.is_goal(problem.initial_state):
        return [], [set(problem.initial_state)]

    frontier = deque([(set(problem.initial_state), [], [set(problem.initial_state)])])
    explored = {start_frozen}

    while frontier:
        curr_state, act_seq, state_seq = frontier.popleft()

        for op in problem.actions:
            if op.is_applicable(curr_state):
                succ_state = op.apply(curr_state)
                succ_frozen = frozenset(succ_state)

                if succ_frozen not in explored:
                    explored.add(succ_frozen)
                    next_seq = act_seq + [op.name]
                    next_states = state_seq + [succ_state]

                    if problem.is_goal(succ_state):
                        return next_seq, next_states

                    frontier.append((succ_state, next_seq, next_states))

    return None, None


def validate_plan(
    initial_state: Set[str],
    goal_state: Set[str],
    actions_map: Dict[str, Action],
    plan: List[str],
) -> Tuple[bool, Optional[str], Optional[Set[str]], List[Set[str]]]:
    """
    Independently verify a candidate plan step-by-step.
    Returns (is_valid, failing_action, unsatisfied_preconditions, state_trace).
    """
    curr_state = set(initial_state)
    trace = [set(curr_state)]

    for act_name in plan:
        if act_name not in actions_map:
            return False, act_name, {"Undefined action"}, trace

        op = actions_map[act_name]
        missing_pos = op.req_pos - curr_state
        present_neg = op.req_neg & curr_state
        unsatisfied = missing_pos | present_neg

        if unsatisfied:
            return False, act_name, unsatisfied, trace

        curr_state = op.apply(curr_state)
        trace.append(set(curr_state))

    if not goal_state.issubset(curr_state):
        return False, "Goal Not Reached", goal_state - curr_state, trace

    return True, None, None, trace


# ==============================================================
# Domain 1: Warehouse Package Transport
# ==============================================================
def get_warehouse_domain() -> Tuple[Set[str], Set[str], List[Action]]:
    actions = [
        Action("Move(A, B)", req_pos={"At(Robot, A)"}, add_eff={"At(Robot, B)"}, del_eff={"At(Robot, A)"}),
        Action("Move(B, A)", req_pos={"At(Robot, B)"}, add_eff={"At(Robot, A)"}, del_eff={"At(Robot, B)"}),
        Action("Move(B, C)", req_pos={"At(Robot, B)"}, add_eff={"At(Robot, C)"}, del_eff={"At(Robot, B)"}),
        Action("Move(C, B)", req_pos={"At(Robot, C)"}, add_eff={"At(Robot, B)"}, del_eff={"At(Robot, C)"}),
        Action(
            "PickUp(Package, A)",
            req_pos={"At(Robot, A)", "At(Package, A)"},
            add_eff={"Holding(Package)"},
            del_eff={"At(Package, A)"},
        ),
        Action(
            "PickUp(Package, B)",
            req_pos={"At(Robot, B)", "At(Package, B)"},
            add_eff={"Holding(Package)"},
            del_eff={"At(Package, B)"},
        ),
        Action(
            "PickUp(Package, C)",
            req_pos={"At(Robot, C)", "At(Package, C)"},
            add_eff={"Holding(Package)"},
            del_eff={"At(Package, C)"},
        ),
        Action(
            "Drop(Package, A)",
            req_pos={"At(Robot, A)", "Holding(Package)"},
            add_eff={"At(Package, A)"},
            del_eff={"Holding(Package)"},
        ),
        Action(
            "Drop(Package, B)",
            req_pos={"At(Robot, B)", "Holding(Package)"},
            add_eff={"At(Package, B)"},
            del_eff={"Holding(Package)"},
        ),
        Action(
            "Drop(Package, C)",
            req_pos={"At(Robot, C)", "Holding(Package)"},
            add_eff={"At(Package, C)"},
            del_eff={"Holding(Package)"},
        ),
    ]
    initial_state = {"At(Robot, A)", "At(Package, A)"}
    goal_state = {"At(Package, C)"}
    return initial_state, goal_state, actions


# ==============================================================
# Domain 2: Locked-Door Navigation
# ==============================================================
def get_locked_door_domain() -> Tuple[Set[str], Set[str], List[Action]]:
    actions = [
        Action("Move(A, B)", req_pos={"At(A)"}, add_eff={"At(B)"}, del_eff={"At(A)"}),
        Action("Move(B, A)", req_pos={"At(B)"}, add_eff={"At(A)"}, del_eff={"At(B)"}),
        Action("PickKey", req_pos={"At(A)", "KeyAt(A)"}, add_eff={"HasKey"}, del_eff={"KeyAt(A)"}),
        Action("Unlock", req_pos={"At(B)", "HasKey"}, add_eff={"Unlocked"}),
        Action("Move(B, C)", req_pos={"At(B)", "Unlocked"}, add_eff={"At(C)"}, del_eff={"At(B)"}),
        Action("Move(C, B)", req_pos={"At(C)", "Unlocked"}, add_eff={"At(B)"}, del_eff={"At(C)"}),
    ]
    initial_state = {"At(A)", "KeyAt(A)"}
    goal_state = {"At(C)"}
    return initial_state, goal_state, actions


# ==============================================================
# Verification Suite Across Both Domains
# ==============================================================
def run_all_tests() -> None:
    print("=" * 70)
    print("PART 1: DOMAIN 1 (WAREHOUSE PACKAGE TRANSPORT) TESTS")
    print("=" * 70)

    init_wh, goal_wh, actions_wh = get_warehouse_domain()
    actions_map_wh = {op.name: op for op in actions_wh}

    # Test A: Solvable Problem
    print("\n[Test A: Solvable Problem]")
    prob_a = PlanningProblem(init_wh, goal_wh, actions_wh)
    plan_a, states_a = bfs_planner(prob_a)
    assert plan_a == ["PickUp(Package, A)", "Move(A, B)", "Move(B, C)", "Drop(Package, C)"]
    print(f"Plan Found: {plan_a}")
    print(f"Plan Length: {len(plan_a)} steps")
    for idx, st in enumerate(states_a):
        print(f"  S{idx}: {sorted(st)}")
    valid, _, _, _ = validate_plan(init_wh, goal_wh, actions_map_wh, plan_a)
    assert valid, "Test A plan failed independent validation"
    print(f"Plan Validity Check: {valid}")

    # Test B: Impossible Problem (PickUp removed)
    print("\n[Test B: Impossible Problem (No PickUp Action)]")
    no_pickup = [op for op in actions_wh if not op.name.startswith("PickUp")]
    prob_b = PlanningProblem(init_wh, goal_wh, no_pickup)
    plan_b, _ = bfs_planner(prob_b)
    assert plan_b is None, "Test B should have no valid plan"
    print(f"Result: {plan_b if plan_b is not None else 'No plan found'}")

    # Test C: Irrelevant Actions Check
    print("\n[Test C: Irrelevant Actions Check]")
    plan_c, _ = bfs_planner(prob_a)
    assert plan_c is not None and plan_c[0].startswith("PickUp"), "Goal requires package delivery"
    robot_only_ok, fail_c, missing_c, _ = validate_plan(
        init_wh, goal_wh, actions_map_wh, ["Move(A, B)", "Move(B, C)"]
    )
    assert (not robot_only_ok) and fail_c == "Goal Not Reached" and missing_c == {"At(Package, C)"}
    print("Result: Planner reached At(Package, C); robot-only Move(A,B)->Move(B,C) rejected for missing At(Package, C).")

    print("\n" + "=" * 70)
    print("PART 2: DOMAIN 2 (LOCKED-DOOR NAVIGATION) TESTS")
    print("=" * 70)

    init_ld, goal_ld, actions_ld = get_locked_door_domain()
    actions_map_ld = {op.name: op for op in actions_ld}

    # Task 6(b): BFS Planner Execution
    print("\n[Task 6(b): BFS Planner Execution on Locked-Door Domain]")
    prob_ld = PlanningProblem(init_ld, goal_ld, actions_ld)
    plan_ld, states_ld = bfs_planner(prob_ld)
    assert plan_ld == ["PickKey", "Move(A, B)", "Unlock", "Move(B, C)"]
    print(f"Plan Found: {plan_ld}")
    print(f"Plan Length: {len(plan_ld)} steps")
    for idx, st in enumerate(states_ld):
        label = plan_ld[idx - 1] if idx > 0 else "Initial"
        print(f"  Step {idx} ({label}): {sorted(st)}")

    # Task 6(c): Ablation (Remove PickKey)
    print("\n[Task 6(c): Ablation Test - Remove PickKey]")
    no_key_actions = [op for op in actions_ld if op.name != "PickKey"]
    prob_no_key = PlanningProblem(init_ld, goal_ld, no_key_actions)
    plan_no_key, _ = bfs_planner(prob_no_key)
    assert plan_no_key is None, "Task 6(c) should fail without PickKey"
    print(f"Result with PickKey removed: {plan_no_key if plan_no_key is not None else 'No plan found'}")

    # Task 6(d): Validate [Move(A, B), Unlock, Move(B, C)]
    print("\n[Task 6(d): Step-by-Step Validation of Candidate Plan]")
    candidate_seq = ["Move(A, B)", "Unlock", "Move(B, C)"]
    is_ok, fail_act, missing, _ = validate_plan(init_ld, goal_ld, actions_map_ld, candidate_seq)
    assert (not is_ok) and fail_act == "Unlock" and missing == {"HasKey"}
    print(f"Tested Candidate: {candidate_seq}")
    print(f"Plan Valid: {is_ok}")
    print(f"First Invalid Action: {fail_act}")
    print(f"Unsatisfied Precondition(s): {sorted(missing)}")

    # Task 7: LLM Plan Validation & Revision
    print("\n[Task 7: Compare LLM Plans Across Two Domains]")
    llm_initial = ["Move(A, B)", "Unlock", "Move(B, C)"]
    ok1, f1, m1, _ = validate_plan(init_ld, goal_ld, actions_map_ld, llm_initial)
    assert not ok1
    print(f"LLM Initial Proposal: {llm_initial} -> Valid: {ok1}, Error: {f1} requires {sorted(m1)}")

    llm_detour = ["PickKey", "Move(A, B)", "Unlock", "Move(B, A)", "Move(A, B)", "Move(B, C)"]
    ok_detour, _, _, _ = validate_plan(init_ld, goal_ld, actions_map_ld, llm_detour)
    assert ok_detour and len(llm_detour) > len(plan_ld)
    print(f"LLM Suboptimal Detour: {llm_detour} -> Valid: {ok_detour}, Optimal Length: {len(llm_detour) == len(plan_ld)}")

    llm_revised = ["PickKey", "Move(A, B)", "Unlock", "Move(B, C)"]
    ok2, _, _, _ = validate_plan(init_ld, goal_ld, actions_map_ld, llm_revised)
    assert ok2 and len(llm_revised) == len(plan_ld)
    print(f"LLM Revised Proposal: {llm_revised} -> Valid: {ok2}, Optimal Length: {len(llm_revised) == len(plan_ld)}")


if __name__ == "__main__":
    run_all_tests()
