% Prolog Knowledge Base for Warehouse Logical Planning
% Defines action preconditions, add-list, and delete-list effects

% action(Name, Preconditions, AddEffects, DeleteEffects)
action(move(Item, Src, Dst),
       [at(Item, Src), empty(Dst)],
       [at(Item, Dst), empty(Src)],
       [at(Item, Src), empty(Dst)]).

% Initial and goal state declarations
initial_state([at(box1, locA), empty(locB), empty(locC)]).
goal_state([at(box1, locC)]).
