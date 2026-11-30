import math
import random
from typing import Callable

from player_bg import BGPlayer
from seahorse.game.action import Action
from seahorse.game.game_state import GameState


class MyPlayerBG(BGPlayer):
    """
    Joueur pour le Morpion et le Puissance 4.

    Vous complétez les quatre stratégies ci-dessous (Parties 1 à 4 du Module 3) :
      - minimax_strategy       (Partie 1)
      - alpha_beta_strategy    (Partie 2)
      - halpha_beta_strategy   (Partie 3)
      - your_heuristic         (Partie 4)

    Ne modifiez pas les fichiers des jeux (board_bg.py, game_state_*.py, player_bg.py).
    """

    def __init__(self, piece_type: str, name: str = "bob", strategy: str = "random") -> None:
        super().__init__(piece_type, name)
        self.strategy = strategy

    def random_strategy(self, current_state: GameState) -> Action:
        possible_actions = current_state.get_possible_stateful_actions()
        return random.choice(list(possible_actions))

    # ------------------------------------------------------------------
    # Partie 1 - Minimax
    # ------------------------------------------------------------------
    def minimax_strategy(self, currentState: GameState):
        def max_value(state: GameState):
            if state.is_done():
                return state.get_player_score(self), None
            max_score = -math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = min_value(transition_state)
                if score > max_score:
                    max_score = score
                    best_action = action
            return (max_score, best_action)

        def min_value(state: GameState):
            if state.is_done():
                return state.get_player_score(self), None
            min_score = math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = max_value(transition_state)
                if score < min_score:
                    min_score = score
                    best_action = action
            return (min_score, best_action)

        (score, action) = max_value(currentState)
        return action

    # ------------------------------------------------------------------
    # Partie 2 - Élagage alpha-beta
    # ------------------------------------------------------------------
    def alpha_beta_strategy(self, currentState: GameState):
        def max_value(state: GameState, alpha, beta):
            if state.is_done():
                return state.get_player_score(self), None
            max_score = -math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = min_value(transition_state,alpha,beta)
                if score > max_score:
                    max_score = score
                    best_action = action
                    alpha = max(alpha, max_score)
                if max_score >= beta:
                    return max_score, best_action
            return (max_score, best_action)

        def min_value(state: GameState, alpha, beta):
            if state.is_done():
                return state.get_player_score(self), None
            min_score = math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = max_value(transition_state, alpha, beta)
                if score < min_score:
                    min_score = score
                    best_action = action
                    beta = min(beta, min_score)
                if min_score <= alpha:
                    return (min_score, best_action)
            return (min_score, best_action)

        return max_value(currentState, -math.inf, math.inf)[1]
    
    # ------------------------------------------------------------------
    # Partie 3 - Alpha-beta à profondeur limitée (profondeur 6)
    # ------------------------------------------------------------------
    def halpha_beta_strategy(self, currentState: GameState, heuristic: Callable):
        def max_value(state: GameState, alpha, beta, depth):
            if state.is_done():
                return state.get_player_score(self), None
            if depth == 0:
                return heuristic(state), None
            max_score = -math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = min_value(transition_state,alpha,beta,depth-1)
                if score > max_score:
                    max_score = score
                    best_action = action
                    alpha = max(alpha, max_score)
                if max_score >= beta:
                    return max_score, best_action
            return (max_score, best_action)
            
        def min_value(state: GameState, alpha, beta, depth):
            if state.is_done() or depth == 0:
                return state.get_player_score(self), None
            if depth == 0:
                return heuristic(state), None
            min_score = math.inf
            best_action = None
            for action in state.get_possible_stateful_actions():
                transition_state = action.get_next_game_state()
                score, _ = max_value(transition_state, alpha, beta, depth-1)
                if score < min_score:
                    min_score = score
                    best_action = action
                    beta = min(beta, min_score)
                if min_score <= alpha:
                    return (min_score, best_action)
            return (min_score, best_action)

        return max_value(currentState, -math.inf, math.inf, 6)[1]

    def naive_heuristic(self, state: GameState):
        return 0 if not state.is_done() else state.get_player_score(self)

    # ------------------------------------------------------------------
    # Partie 4 - Votre heuristique d'évaluation
    # ------------------------------------------------------------------
    def your_heuristic(self, state: GameState):
        if state.is_done():
            return state.get_player_score(self)

        env = state.get_rep().get_env()
        rows, cols = state.get_rep().get_dimensions()
        my_piece = self.get_piece_type()

        if rows == 3 and cols == 3:
            target = 3
        else:
            target = 4

        heuristic_value = 0

        middle_column = cols // 2
        for r in range(rows):
            piece = env.get((r, middle_column))
            if piece is not None:
                if piece.get_type() == my_piece:
                    heuristic_value += 3
                else:
                    heuristic_value -= 3

        player_threats = []
        opponent_threats = []

        directions = [[0, 1], [1, 0], [1, 1], [1, -1]]

        for r in range(rows):
            for c in range(cols):
                for d in directions:
                    end_r = r + (target - 1) * d[0]
                    end_c = c + (target - 1) * d[1]

                    if end_r >= 0 and end_r < rows and end_c >= 0 and end_c < cols:
                        player_count = 0
                        opponent_count = 0
                        empty_cell = None

                        for step in range(target):
                            cell = (r + step * d[0], c + step * d[1])
                            piece = env.get(cell)
                            if piece is None:
                                empty_cell = cell
                            elif piece.get_type() == my_piece:
                                player_count += 1
                            else:
                                opponent_count += 1

                        if player_count > 0 and opponent_count > 0:
                            continue

                        if player_count == target:
                            heuristic_value += 100
                        elif player_count == target - 1:
                            heuristic_value += 10
                            if empty_cell is not None and empty_cell not in player_threats:
                                player_threats.append(empty_cell)
                        elif player_count == target - 2:
                            heuristic_value += 3
                        elif player_count == 1:
                            heuristic_value += 1

                        if opponent_count == target:
                            heuristic_value -= 100
                        elif opponent_count == target - 1:
                            heuristic_value -= 10
                            if empty_cell is not None and empty_cell not in opponent_threats:
                                opponent_threats.append(empty_cell)
                        elif opponent_count == target - 2:
                            heuristic_value -= 3
                        elif opponent_count == 1:
                            heuristic_value -= 1

        if len(player_threats) >= 2:
            heuristic_value += 50
        if len(opponent_threats) >= 2:
            heuristic_value -= 50

        return heuristic_value / (abs(heuristic_value) + 100.0)

    def compute_action(self, current_state: GameState, **kwargs) -> Action:
        if self.strategy == "random":
            return self.random_strategy(current_state)
        elif self.strategy == "minimax":
            return self.minimax_strategy(current_state)
        elif self.strategy == "alphabeta":
            return self.alpha_beta_strategy(current_state)
        elif self.strategy == "h_alphabeta":
            return self.halpha_beta_strategy(current_state, heuristic=self.naive_heuristic)
        elif self.strategy == "your_player":
            return self.halpha_beta_strategy(current_state, heuristic=self.your_heuristic)
        else:
            raise ValueError("Stratégie invalide")

