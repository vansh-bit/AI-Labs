"""
Warehouse Logical Planning Agent
Course: CS F407 - Artificial Intelligence
Implements STRIPS-style action schemas and Breadth-First Search (BFS).
"""

from collections import deque


class Action:
    """Represents a propositional planning operator with preconditions and effects."""

    def __init__(self, name, pos_pre, neg_pre, pos_eff, neg_eff):
        self.name = name
        self.pos_pre = set(pos_pre)
        self.neg_pre = set(neg_pre)
        self.pos_eff = set(pos_eff)
        self.neg_eff = set(neg_eff)

    def is_applicable(self, state):
        """Return True iff every positive precondition holds and no negative precondition holds."""
        return self.pos_pre.issubset(state) and self.neg_pre.isdisjoint(state)

    def apply(self, state):
        """Compute successor state by removing negative effects before adding positive effects."""
        updated = (set(state) - self.neg_eff) | self.pos_eff
        return frozenset(updated)


def run_planner(initial_state, goal_state, actions):
    """Search for a shortest valid action sequence using Breadth-First Search."""
    start_state = frozenset(initial_state)
    goal_props = set(goal_state)

    bfs_queue = deque([(start_state, [])])
    seen_states = {start_state}

    while bfs_queue:
        curr_state, plan_steps = bfs_queue.popleft()

        # Terminate once all goal propositions are entailed by the current state
        if goal_props.issubset(curr_state):
            return plan_steps, curr_state

        for op in actions:
            if op.is_applicable(curr_state):
                succ_state = op.apply(curr_state)
                if succ_state not in seen_states:
                    seen_states.add(succ_state)
                    bfs_queue.append((succ_state, plan_steps + [op.name]))

    return None, None


def verify_plan(initial_state, goal_state, actions, plan_steps):
    """Replay a plan step-by-step to verify applicability and goal satisfaction."""
    op_map = {op.name: op for op in actions}
    state = frozenset(initial_state)
    trace = [state]
    for step_name in plan_steps:
        op = op_map.get(step_name)
        if op is None or not op.is_applicable(state):
            return False, trace
        state = op.apply(state)
        trace.append(state)
    return set(goal_state).issubset(state), trace


def create_actions(include_pickup=True):
    """Build Move, PickUp, and Drop operators for the A <-> B <-> C warehouse."""
    operators = []
    rooms = ["A", "B", "C"]
    edges = [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B")]

    for src, dst in edges:
        operators.append(
            Action(
                name=f"Move({src}, {dst})",
                pos_pre=[f"At(Robot, {src})"],
                neg_pre=[],
                pos_eff=[f"At(Robot, {dst})"],
                neg_eff=[f"At(Robot, {src})"],
            )
        )

    for room in rooms:
        if include_pickup:
            operators.append(
                Action(
                    name=f"PickUp(Package, {room})",
                    pos_pre=[f"At(Robot, {room})", f"At(Package, {room})"],
                    neg_pre=["Holding(Package)"],
                    pos_eff=["Holding(Package)"],
                    neg_eff=[f"At(Package, {room})"],
                )
            )

        operators.append(
            Action(
                name=f"Drop(Package, {room})",
                pos_pre=[f"At(Robot, {room})", "Holding(Package)"],
                neg_pre=[],
                pos_eff=[f"At(Package, {room})"],
                neg_eff=["Holding(Package)"],
            )
        )

    return operators


if __name__ == "__main__":
    start_facts = ["At(Robot, A)", "At(Package, A)"]
    target_facts = ["At(Package, C)"]

    print("--- Test A: Solvable Warehouse Problem ---")
    all_ops = create_actions(include_pickup=True)
    plan_sol, end_state = run_planner(start_facts, target_facts, all_ops)
    assert plan_sol is not None, "Expected a valid plan for Test A"
    is_valid, trace = verify_plan(start_facts, target_facts, all_ops, plan_sol)
    assert is_valid, "Returned plan failed step-by-step verification"
    print("Plan found:", plan_sol)
    for step_idx, st in enumerate(trace):
        print(f"  S{step_idx}: {sorted(st)}")
    print("Final State:", sorted(end_state))

    print("\n--- Test B: Impossible Problem (PickUp Removed) ---")
    no_pickup_ops = create_actions(include_pickup=False)
    plan_fail, _ = run_planner(start_facts, target_facts, no_pickup_ops)
    assert plan_fail is None, "Expected no plan when PickUp is removed"
    print("No plan found")

    print("\n--- Test C: Irrelevant Actions / Robot-Only Goal ---")
    robot_only_goal = ["At(Robot, C)"]
    plan_robot, end_robot = run_planner(start_facts, robot_only_goal, all_ops)
    assert plan_robot == ["Move(A, B)", "Move(B, C)"]
    assert "At(Package, A)" in end_robot and "At(Package, C)" not in end_robot
    print("Goal = Robot at C -> Plan:", plan_robot)
    print("Package remains at A because the goal only requires At(Robot, C).")
