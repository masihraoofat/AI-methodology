# Module 3 — Recherche adversarielle (Morpion & Puissance 4)

Cet exercice vous fait démarrer avec la librairie **seahorse** (celle du projet) et
implémenter, pas à pas, les stratégies de recherche adversarielle.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate        # ou venv\Scripts\activate.bat sous Windows
pip install seahorse
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `board_bg.py`, `player_bg.py` | Plateau et joueur génériques (**ne pas modifier**) |
| `game_state_tictac.py` | État de jeu du Morpion (**ne pas modifier**) |
| `game_state_connect4.py` | État de jeu du Puissance 4 (**ne pas modifier**) |
| `main.py` | Lanceur des scénarios (**ne pas modifier**) |
| `my_player_bg.py` | **Le fichier que vous complétez** |

## Ce que vous complétez dans `my_player_bg.py`

| Partie | Méthode | Idée |
|---|---|---|
| 1 | `minimax_strategy` | minimax (`max_value` / `min_value`) |
| 2 | `alpha_beta_strategy` | élagage alpha-beta |
| 3 | `halpha_beta_strategy` | alpha-beta à profondeur limitée (6) + heuristique |
| 4 | `your_heuristic` | votre propre évaluation des états intermédiaires |

Les quatre parties sont **indépendantes** : sur INGInious, chacune est corrigée
séparément (les autres méthodes sont fournies en version de référence). Vous
pouvez donc valider une partie sans avoir terminé les autres.

## Lancer un scénario

```bash
python3 main.py --scenario S1
```

| Scénario | Match |
|---|---|
| `test` | Random vs Random (morpion) — vérifie que tout tourne |
| `S1` | Random (X) vs **Minimax** (O) — morpion |
| `S2` | Random (X) vs **Minimax** (O) — Puissance 4 *(très lent : vous pouvez interrompre)* |
| `S3` | Random (X) vs **AlphaBeta** (O) — morpion |
| `S4` | Random (X) vs **AlphaBeta** (O) — Puissance 4 *(lent : vous pouvez interrompre)* |
| `S5` | **Minimax** (X) vs **AlphaBeta** (O) — morpion |
| `S6` | Random (X) vs **AlphaBeta profondeur-6** (O) — Puissance 4 |
| `S7` | **Votre agent** (X) vs AlphaBeta-naïf (O) — Puissance 4 |

Options : `--quiet` (ne pas afficher chaque coup), `--seed N` (fixe le hasard du
joueur aléatoire).

## Interface utile de `state` (un `GameState` de seahorse)

- `state.is_done()` — l'état est-il terminal ?
- `state.get_possible_stateful_actions()` — les actions possibles
- `action.get_next_game_state()` — l'état résultant d'une action
- `state.get_player_score(joueur)` — le score d'un joueur
- `state.compute_next_player()` — le joueur adverse
- `state.get_rep().get_env()` / `.get_dimensions()` — le plateau (Partie 4)
