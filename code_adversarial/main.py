"""Lanceur local des scénarios du Module 3 (recherche adversarielle).

Exécution en local, sans serveur ni interface graphique :

    python3 main.py --scenario S1

Scénarios disponibles : test, S1, S2, S3, S4, S5, S6, S7.
"""
import argparse
import random
import time

from board_bg import BGBoard
from game_state_tictac import GameStateTictac
from game_state_connect4 import GameStateConnect4
from my_player_bg import MyPlayerBG

SCENARIOS = {
    "test": ("random", "random", "tictactoe", "Random (X) vs Random (O) sur le morpion (vérifie que tout fonctionne)"),
    "S1": ("random", "minimax", "tictactoe", "Random (X) vs Minimax (O) sur le morpion"),
    "S2": ("random", "minimax", "connect4", "Random (X) vs Minimax (O) sur le Puissance 4 (TRÈS lent : vous pouvez interrompre)"),
    "S3": ("random", "alphabeta", "tictactoe", "Random (X) vs AlphaBeta (O) sur le morpion"),
    "S4": ("random", "alphabeta", "connect4", "Random (X) vs AlphaBeta (O) sur le Puissance 4 (lent : vous pouvez interrompre)"),
    "S5": ("minimax", "alphabeta", "tictactoe", "Minimax (X) vs AlphaBeta (O) sur le morpion"),
    "S6": ("random", "h_alphabeta", "connect4", "Random (X) vs AlphaBeta profondeur-6 (O) sur le Puissance 4"),
    "S7": ("your_player", "h_alphabeta", "connect4", "Votre agent (X) vs AlphaBeta-naïf (O) sur le Puissance 4"),
}


def initial_state(game, p1, p2):
    players = [p1, p2]
    scores = {p1.get_id(): 0, p2.get_id(): 0}
    if game == "connect4":
        return GameStateConnect4(scores, p1, players, BGBoard(env={}, dim=[6, 7]))
    return GameStateTictac(scores, p1, players, BGBoard(env={}, dim=[3, 3]))


def play(game, p1, p2, show_moves=True):
    state = initial_state(game, p1, p2)
    id2p = {p1.get_id(): p1, p2.get_id(): p2}
    n = 0
    while not state.is_done():
        current = id2p[state.get_active_player().get_id()]
        action = current.compute_action(state)
        state = action.get_next_game_state()
        n += 1
        if show_moves:
            print(f"--- coup {n} ({current.get_name()}) ---")
            print(state.get_rep())
    return state, n


def announce(state, p1, p2):
    s = state.get_scores()
    s1, s2 = s[p1.get_id()], s[p2.get_id()]
    if s1 > s2:
        print(f"Vainqueur : {p1.get_name()} (X)")
    elif s2 > s1:
        print(f"Vainqueur : {p2.get_name()} (O)")
    else:
        print("Match nul.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true", help="ne pas afficher chaque coup")
    args = parser.parse_args()

    if args.scenario not in SCENARIOS:
        print("Scénario invalide. Choix : " + ", ".join(SCENARIOS))
        raise SystemExit(1)

    s1, s2, game, desc = SCENARIOS[args.scenario]
    print(f"[{args.scenario}] {desc}")
    random.seed(args.seed)

    p1 = MyPlayerBG("X", name=f"{game}_{s1}_1", strategy=s1)
    p2 = MyPlayerBG("O", name=f"{game}_{s2}_2", strategy=s2)

    t0 = time.time()
    state, n = play(game, p1, p2, show_moves=not args.quiet)
    print(state.get_rep())
    announce(state, p1, p2)
    print(f"{n} coups joués — {time.time() - t0:.2f} s")
