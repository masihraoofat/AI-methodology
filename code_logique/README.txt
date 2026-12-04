Module 6 — Logique propositionnelle (installabilité de paquets)
===============================================================

Archive unique regroupant le code des DEUX parties du module. Tous les fichiers
sont dans ce dossier. Aucune dépendance externe (Python standard).

Les deux parties sont indépendantes (la Partie 2 ne dépend pas de la Partie 1 :
les clauses y sont fournies directement).

--- Partie 1 : Transformation en CNF ---------------------------------
  cnf.py            fichier à compléter (fonction to_cnf) et à soumettre
  logic.py          représentation des formules (Var/Not/And/Or/Implies/Iff)
                    — ne pas modifier
  main_cnf.py       démonstration : règles d'installation -> CNF

  À implémenter dans cnf.py :
    to_cnf(formula) -> liste de clauses (ensembles d'entiers signés),
                       logiquement équivalente à la formule d'entrée.
  Algorithme : (1) éliminer implications/équivalences ; (2) pousser les
  négations (De Morgan) ; (3) distribuer les OR sur les AND.

  Tester :   python3 main_cnf.py
  Soumettre : cnf.py sur INGInious.

--- Partie 2 : Résolution et installabilité --------------------------
  resolution.py     fichier à compléter (fonction is_satisfiable) et à soumettre
  packages.py       encodage de l'exemple Opium — ne pas modifier
  main_resolution.py démonstration : installabilité de quelques paquets
  instance_1.txt à instance_4.txt : quatre instances de difficulté croissante
                    (instance_4 : ~100 paquets, test de passage à l'échelle)

  À implémenter dans resolution.py :
    is_satisfiable(clauses) -> True si satisfiable, False si la résolution
                               dérive la clause vide.
  Règle : (A ou x) et (¬x ou B) => (A ou B) ; clause vide dérivée => insatisfiable.
  Représentation : une clause est un ensemble de littéraux ; un littéral est un
  entier signé (+id / -id), comme en sortie de la Partie 1.

  Tester :   python3 main_resolution.py
  Soumettre : resolution.py sur INGInious.
