# Logical Reasoning for Planning

## Overview
This directory contains the complete laboratory submission for **Logical Reasoning for Planning** (`planning_lab_revised.pdf`), demonstrating how formal propositional logic and BFS state-space search solve planning across two domains (**Warehouse Delivery** and **Locked-Door Navigation**), complemented by an independent step-by-step plan validator (`validate_plan`) and Prolog-based verification.

## Contents
- [`planning_lab_revised.pdf`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/planning_lab_revised.pdf): Revised laboratory specification document.
- [`logical_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logical_planner.py): Standalone Python implementation featuring:
  - STRIPS-style `Action` schemas with positive/negative preconditions and add/delete effects.
  - Action applicability theorem prover ($S \models \text{Preconditions}(a)$).
  - Breadth-First Search (BFS) state-space planning engine (`PlanningProblem`).
  - Reusable step-by-step plan validator (`validate_plan`).
  - Warehouse test oracles (Tests A, B, C) and Section 8 embedded Prolog Horn-clause verifier (Tasks 8–10).
- [`locked_door_planner.py`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/locked_door_planner.py): Section 4 Locked-Door Navigation domain (Tasks 6 & 7) reusing `Action`, `PlanningProblem`, and `validate_plan` to solve the key-and-door problem, detect unreachability when `PickKey` is removed, diagnose `[Move(A, B), Unlock, Move(B, C)]`, and compare/revise LLM candidate plans.
- [`planner.pl`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/planner.pl): Declarative Prolog knowledge base for external SWI-Prolog engines.
- [`logical_planning_notebook.ipynb`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/logical_planning_notebook.ipynb): Interactive Jupyter notebook reproducing both planning domains, validator checks, and Prolog verification.
- [`SUBMISSION_REPORT.md`](file:///Users/vanshsharma/Documents/AI%20Labs/Logical_Planning/SUBMISSION_REPORT.md): Comprehensive academic report covering Tasks 0–10 and all reflection questions.

## Quick Execution
Run both planning scripts directly from terminal:
```bash
python3 Logical_Planning/logical_planner.py
python3 Logical_Planning/locked_door_planner.py
```
