%-----------------------------------------------------------------------------%
% Inspiré par ACC Basketball Schedule (prob011 in csplib) 
%             Highly constrained college basketball scheduling (van Voorhis et al.)
%-----------------------------------------------------------------------------%
include "globals.mzn";

% Énumérations des équipes participant au tournoi
enum equipes = {CO, TA, HO, DA, NA, MU, AL, UT};

% Lieux de rencontres des equipes (0 = pas de rencontre).
% Tout lieu i, tel que 0 < i <= card(equipes), 
% est designé comme le domicile de l'équipe associée par la relation to_enum(equipe, i)
set of int: terrains = 0..card(equipes);

% Étendue du tournoi (en jours)
int: d = 16;
set of int: jours = 1..d;

% Calendrier de placement des matchs
array[equipes, jours] of terrains: calendrier;

% Nombres de rencontres entre deux equipes
array[equipes, equipes] of 0..2: rencontres;

% Tuples des dates de match entre deux équipes

% Variable objectif à maximiser
int: objectif_match_espaces;
int: _objective;

test check(bool: b,string: s) =
  if b then true else trace_stdout("ERROR: "++s++"\n",false) endif;
    
%Deux equipes doivent jouer sur le même terrain
test check_deux_equipes() =
  forall(j in jours, e1 in equipes)(check(calendrier[e1,j] != 0 -> (sum(e2 in equipes where e1 != e2)(bool2int(calendrier[e1,j] == calendrier[e2,j])) == 1), "équipe \(e1) le jour \(j) devrait jouer avec une seule autre équipe ou ne pas jouer"));

% Les équipes se rencontrent sur le terrain associé à l'une des deux equipes
test check_terrain_match() =
  forall(j in jours, e1 in equipes)(check(if calendrier[e1,j] != 0 /\ calendrier[e1,j] != e1 then sum(e2 in equipes where e2 != e1)(bool2int(calendrier[e2,j] == e2 /\ calendrier[e1,j] == e2)) == 1 endif,
  "équipe \(e1) le jour \(j) joue ne joue pas sur son terrain ou celui de son adversaire"));

% Une equipe joue moins de la moitié du temps du tournoi à domicile
test check_moitie_temps() =
  forall(e in equipes)(check(sum(j in jours)(bool2int(calendrier[e,j] == e)) < d div 2,
  "équipe \(e) joue à domicile la moitié du temps ou plus"));


% Les équipes se rencontrent toutes deux fois
test check_nombre_rencontre() =
  forall(e1, e2 in equipes where e1 != e2)(check(sum(j in jours)(bool2int(calendrier[e1, j] == calendrier[e2, j] /\ calendrier[e1, j] != 0)) == 2,
  "équipes \(e1) et \(e2) ne se rencontre pas deux fois"));

% Les rencontres entres deux même équipes doivent être espacées de trois jours minimum
test check_deux_match_espacee() =
  forall(e1, e2 in equipes, i, j in jours where e1 != e2 /\ i != j)(
  check((calendrier[e1,j] != 0 /\ calendrier[e1,i] != 0 /\ calendrier[e1,j] == calendrier[e2,j] /\ calendrier[e1,i] == calendrier[e2,i]) -> abs(j - i) > 3,
  "matchs (jours \(i) et \(j)) des équipes \(e1) et \(e2) ne sont pas espacés de trois jours"));

% La deuxième rencontre entre deux équipes ne doit pas être au même endroit que la première
test check_endroits_differents() =
   forall(e1, e2 in equipes, i, j in jours where e1 != e2 /\ i != j)(
   check((calendrier[e1,j] != 0 /\ calendrier[e1,i] != 0 /\ calendrier[e1,j] == calendrier[e2,j] /\ calendrier[e1,i] == calendrier[e2,i]) -> calendrier[e1,j] != calendrier[e1,i],
  "matchs (jours \(i) et \(j)) des équipes \(e1) et \(e2) sont sur le même terrain"));

% Vérification de la valeur objectif pour une solution donnée
test check_objectif() =
  let {
    int: temp = sum(e1, e2 in equipes, i, j in jours where e1 < e2 /\ i < j)(
    bool2int(calendrier[e1,j] != 0 /\ calendrier[e1,i] != 0 /\ calendrier[e1,i] == calendrier[e2,i] /\ calendrier[e1,j] == calendrier[e2,j] /\ abs(i - j) > 6));
  } in
  check(_objective == temp, "La valeur objectif (\(_objective)) est incorrecte, elle devrait être de \(temp)");

% Maximiser le nombre de match retour espacés de 6 jours ou plus

%-----------------------------------------------------------------------------%

% Affichage du calendrier par equipes et par jours puis du résultat de la fonction objectif.
% Lorsqu'une équipe ne joue pas, l'emplacement de match reste vide sinon elle contient le nom de l'équipie adverse.
% Si une équipe ne joue pas à domicile, un "@" précède le nom de l'équipe adverse.
output [
  if check_deux_equipes()
  /\ check_terrain_match()
  /\ check_moitie_temps()
  /\ check_nombre_rencontre()
  /\ check_deux_match_espacee()
  /\ check_endroits_differents()
  /\ check_objectif()
  then "CORRECT"
  else "INCORRECT"
  endif
];