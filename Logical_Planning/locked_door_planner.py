#!/usr/bin/env python3
"""
Second Planning Domain: Locked-Door Navigation Problem (Section 4, Tasks 6 & 7)
Course: CS F407 - Artificial Intelligence
Reference: planning_lab_revised.pdf

Reuses the exact STRIPS Action, PlanningProblem (BFS), and validate_plan machinery
from logical_planner.py while swapping only the domain description.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Set

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from logical_planner import Action, PlanningProblem, validate_plan


LOCKED_DOOR_INITIAL: Set[str] = {"At(A)", "KeyAt(A)"}
LOCKED_DOOR_GOAL: Set[str] = {"At(C)"}


def create_locked_door_actions(allow_pick_key: bool = True) -> List[Action]:
    """
    Construct the six STRIPS actions for the Locked-Door Navigation Problem:
      Move(A, B), Move(B, A), PickKey, Unlock, Move(B, C), Move(C, B).
    """
    actions = [
        Action(
            name="Move(A, B)",
            pos_preconds={"At(A)"},
            pos_effects={"At(B)"},
            neg_effects={"At(A)"},
        ),
        Action(
            name="Move(B, A)",
            pos_preconds={"At(B)"},
            pos_effects={"At(A)"},
            neg_effects={"At(B)"},
        ),
    ]
    if allow_pick_key:
        actions.append(
            Action(
                name="PickKey",
                pos_preconds={"At(A)", "KeyAt(A)"},
                pos_effects={"HasKey"},
                neg_effects={"KeyAt(A)"},
            )
        )
    actions.extend([
        Action(
            name="Unlock",
            pos_preconds={"At(B)", "HasKey"},
            pos_effects={"Unlocked"},
            neg_effects=set(),
        ),
        Action(
            name="Move(B, C)",
            pos_preconds={"At(B)", "Unlocked"},
            pos_effects={"At(C)"},
            neg_effects={"At(B)"},
        ),
        Action(
            name="Move(C, B)",
            pos_preconds={"At(C)", "Unlocked"},
            pos_effects={"At(B)"},
            neg_effects={"At(C)"},
        ),
    ])
    return actions


def run_locked_door_tasks() -> Dict[str, object]:
    """Execute Tasks 6(b)-(d) and Task 7 LLM candidate plan comparisons."""
    print("=" * 72)
    print("SECTION 4: LOCKED-DOOR NAVIGATION DOMAIN (TASKS 6 & 7)")
    print("=" * 72)

    actions = create_locked_door_actions(allow_pick_key=True)
    problem = PlanningProblem(LOCKED_DOOR_INITIAL, actions, LOCKED_DOOR_GOAL)

    # Task 6(b): Reuse BFS planner
    bfs_res = problem.solve_bfs()
    assert bfs_res["success"] and bfs_res["plan"] == ["PickKey", "Move(A, B)", "Unlock", "Move(B, C)"]
    val_bfs = validate_plan(LOCKED_DOOR_INITIAL, actions, LOCKED_DOOR_GOAL, bfs_res["plan"])
    assert val_bfs["valid"]

    print("\n--- Task 6(b): BFS Shortest Plan & State Trace ---")
    print(f"Initial State : {sorted(LOCKED_DOOR_INITIAL)}")
    print(f"Goal State    : {sorted(LOCKED_DOOR_GOAL)}")
    print(f"Plan Found?   : {bfs_res['success']} (Length: {len(bfs_res['plan'])} steps, Nodes explored: {bfs_res['nodes_explored']})")
    for i, act in enumerate(bfs_res["plan"], 1):
        print(f"  Step {i:02d}: {act}")
    print("State Trace:")
    for idx, st in enumerate(bfs_res["states"]):
        print(f"  S_{idx}: {sorted(st)}")

    # Task 6(c): Remove PickKey
    actions_no_key = create_locked_door_actions(allow_pick_key=False)
    res_no_key = PlanningProblem(LOCKED_DOOR_INITIAL, actions_no_key, LOCKED_DOOR_GOAL).solve_bfs()
    assert not res_no_key["success"]
    print("\n--- Task 6(c): Impossible Problem (PickKey Removed) ---")
    print(f"Plan Found?   : {res_no_key['success']} -> No plan found (Nodes explored: {res_no_key['nodes_explored']})")
    print("[PASS] Correctly halted without inventing a key or unlocking action.")

    # Task 6(d): Validate proposed invalid sequence Move(A, B), Unlock, Move(B, C)
    proposed_invalid = ["Move(A, B)", "Unlock", "Move(B, C)"]
    val_6d = validate_plan(LOCKED_DOOR_INITIAL, actions, LOCKED_DOOR_GOAL, proposed_invalid)
    assert not val_6d["valid"]
    assert val_6d["step_failed"] == 2
    assert val_6d["failed_action"] == "Unlock"
    assert val_6d["missing_pos_preconds"] == {"HasKey"}
    print("\n--- Task 6(d): Validate Sequence [Move(A, B), Unlock, Move(B, C)] ---")
    print(f"Valid?              : {val_6d['valid']}")
    print(f"First invalid step  : Step {val_6d['step_failed']} -> {val_6d['failed_action']}")
    print(f"Unsatisfied precond : {sorted(val_6d['missing_pos_preconds'])}")
    print(f"Validator report    : {val_6d['reason']}")

    # Task 7: Validate and compare LLM-proposed candidate plans across revision rounds
    print("\n--- Task 7: LLM Candidate Plan Validation & Revision Comparison ---")
    shortest_len = len(bfs_res["plan"])
    llm_candidates = [
        (
            "LLM Round 1 (forgets Unlock)",
            ["PickKey", "Move(A, B)", "Move(B, C)"],
        ),
        (
            "LLM Round 2 (valid but redundant detour)",
            ["PickKey", "Move(A, B)", "Unlock", "Move(B, A)", "Move(A, B)", "Move(B, C)"],
        ),
        (
            "LLM Revised Final (after validator error)",
            ["PickKey", "Move(A, B)", "Unlock", "Move(B, C)"],
        ),
    ]
    for label, cand_plan in llm_candidates:
        v = validate_plan(LOCKED_DOOR_INITIAL, actions, LOCKED_DOOR_GOAL, cand_plan)
        same_as_bfs = v["valid"] and (len(cand_plan) == shortest_len)
        print(
            f"  {label:<42} | valid={str(v['valid']):<5} | goal={str(v['goal_reached']):<5} "
            f"| len={len(cand_plan)} (optimal={same_as_bfs}) | {v['reason']}"
        )

    return {
        "bfs": bfs_res,
        "no_key": res_no_key,
        "task_6d": val_6d,
    }


if __name__ == "__main__":
    run_locked_door_tasks()
