% Prolog Knowledge Base for Extended Logical Planning Verification
% Covers Tasks 8, 9, and 10

% --------------------------------------------------------
% Task 8: Connectivity Facts and Movement Applicability
% --------------------------------------------------------
connected(a, b).
connected(b, a).
connected(b, c).
connected(c, b).

can_move(From, To) :-
    connected(From, To).

% --------------------------------------------------------
% Task 9: Single-Step and Sequence Plan Verification
% --------------------------------------------------------
valid_move(From, To) :-
    connected(From, To).

valid_plan([]).
valid_plan([move(From, To) | Tail]) :-
    valid_move(From, To),
    valid_plan(Tail).

% --------------------------------------------------------
% Task 10: Deductive Implication Chain
% --------------------------------------------------------
wet_road.

slippery :-
    wet_road.

reduce_speed :-
    slippery.
