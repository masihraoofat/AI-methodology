% Masih Raoofat (2302222)

include "globals.mzn";

% États possibles pour une case du terrain
% V = Vide
% B = Tour bleue
% R = Tour rouge
enum etat = {V, B, R};

% Dimension du terrain (carré)
int: n;
set of int: dim = 1..n;

% État du terrain
array[dim, dim] of var etat: terrain;

% Variable objectif à maximiser
var int: total_commun;

%-----------------------------------------------------------------------------%
% Partie étudiant
%-----------------------------------------------------------------------------%
constraint count(terrain, B) = count(terrain, R);
constraint total_commun = count(terrain, B);
constraint forall(row in 1..n, blue_col in 1..n, other_col in 1..n) (
  if terrain[row, blue_col] = B then
    terrain[row, other_col] != R
  else
    true
  endif
);
constraint forall(col in 1..n, blue_row in 1..n, other_row in 1..n) (
  if terrain[blue_row, col] = B then
    terrain[other_row, col] != R
  else
    true
  endif
);
constraint forall(blue_row in 1..n, blue_col in 1..n, other_row in 1..n, other_col in 1..n) (
  if blue_row - blue_col = other_row - other_col then
    if terrain[blue_row, blue_col] = B then
      terrain[other_row, other_col] != R
    else
      true
    endif
  else
    true
  endif
);
constraint forall(blue_row in 1..n, blue_col in 1..n, other_row in 1..n, other_col in 1..n) (
  if blue_row + blue_col = other_row + other_col then
    if terrain[blue_row, blue_col] = B then
      terrain[other_row, other_col] != R
    else
      true
    endif
  else
    true
  endif
);

solve maximize total_commun;
%-----------------------------------------------------------------------------%
output 
["Terrain :\n"]
++
[if j = 1 then "["  endif ++ if fix(terrain[i,j]) == V then "_" else show(terrain[i,j]) endif ++ if j = n then "]\n" else "," endif | i in 1..n, j in 1..n]
++
["\n"]
++
["Total de tours commun: " ++ show(total_commun)]
