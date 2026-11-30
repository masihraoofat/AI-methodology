import copy
import json
from typing import Generator, Optional

from board_bg import BGBoard
from player_bg import BGPlayer

from seahorse.game.stateful_action import StatefulAction
from seahorse.game.stateless_action import StatelessAction
from seahorse.game.game_layout.board import Piece
from seahorse.game.game_state import GameState
from seahorse.game.representation import Representation
from seahorse.player.player import Player
from seahorse.utils.serializer import Serializable


class GameStateTictac(GameState):

    def __init__(self, scores: dict, active_player: Player, players: list[Player], rep: BGBoard, *_, **__) -> None:
        super().__init__(scores, active_player, players, rep)
        self.num_pieces = self.get_rep().get_dimensions()[0] * self.get_rep().get_dimensions()[1]

    def get_num_pieces(self) -> int:
        return self.num_pieces

    def is_done(self) -> bool:
        if len(self.rep.get_env().keys()) == self.num_pieces or self.has_won():
            return True
        return False

    def generate_possible_stateful_actions(self) -> Generator[StatefulAction, None, None]:
        current_rep = self.get_rep()
        b = current_rep.get_env()
        d = current_rep.get_dimensions()
        next_player = self.get_active_player()
        for i in range(d[0]):
            for j in range(d[1]):
                if not current_rep.get_env().get((i, j)):
                    copy_b = copy.copy(b)
                    copy_b[(i, j)] = Piece(piece_type=next_player.get_piece_type(), owner=next_player)
                    new_board = BGBoard(copy_b, d)
                    yield StatefulAction(
                        self,
                        GameStateTictac(
                            self.compute_scores(new_board),
                            self.compute_next_player(),
                            self.players,
                            new_board,
                        ),
                    )

    def generate_possible_stateless_actions(self) -> Generator[StatelessAction, None, None]:
        current_rep = self.get_rep()
        d = current_rep.get_dimensions()
        next_player = self.get_active_player()
        for i in range(d[0]):
            for j in range(d[1]):
                if not current_rep.get_env().get((i, j)):
                    yield StatelessAction(
                        {"position": (i, j), "piece_type": next_player.get_piece_type()},
                    )

    def apply_action(self, action: StatelessAction) -> GameState:
        (i, j) = action.data["position"]
        piece_type = action.data["piece_type"]
        current_rep = self.get_rep()
        b = current_rep.get_env()
        d = current_rep.get_dimensions()
        next_player = self.get_active_player()
        copy_b = copy.copy(b)
        copy_b[(i, j)] = Piece(piece_type=piece_type, owner=next_player)
        new_board = BGBoard(copy_b, d)
        return GameStateTictac(
            self.compute_scores(new_board),
            self.compute_next_player(),
            self.players,
            new_board,
        )

    def convert_stateful_action_to_stateless_action(self, stateful_action: StatefulAction) -> StatelessAction:
        prev_env = self.get_rep().get_env()
        next_env = stateful_action.get_next_game_state().get_rep().get_env()
        for pos, piece in next_env.items():
            if pos not in prev_env:
                return StatelessAction({"position": pos, "piece_type": piece.get_type()})
        return None

    def compute_scores(self, representation: Representation) -> dict[int, float]:
        scores = {player.get_id(): 0.0 for player in self.players}
        bound = 2.0
        dim = representation.get_dimensions()[0]
        env = representation.get_env()

        for player in self.players:
            player_id = player.get_id()
            rows, cols, diag1, diag2 = [0] * dim, [0] * dim, 0, 0

            for i in range(dim):
                for j in range(dim):
                    if env.get((i, j), None) and env[(i, j)].get_owner_id() == player_id:
                        rows[i] += 1
                        cols[j] += 1
                        if i == j:
                            diag1 += 1
                        if i + j == dim - 1:
                            diag2 += 1

            if any(count > bound for count in rows + cols) or diag1 > bound or diag2 > bound:
                scores[player_id] = 1.0
                scores[next(iter(set(self.players) - {player})).get_id()] = -1.0

        return scores

    def has_won(self) -> bool:
        return any(score > 0.0 for score in self.scores.values())

    def __str__(self) -> str:
        if not self.is_done():
            return super().__str__()
        return "The game is finished!"

    def to_json(self) -> dict:
        return {i: j for i, j in self.__dict__.items() if not i.startswith("_")}

    @classmethod
    def from_json(cls, data: str, *, next_player: Optional[BGPlayer] = None) -> Serializable:
        d = json.loads(data)
        return cls(**{**d, "scores": {int(k): v for k, v in d["scores"].items()},
                      "players": [BGPlayer.from_json(json.dumps(x)) if not isinstance(x, str) else next_player for x in d["players"]],
                      "active_player": next_player, "rep": BGBoard.from_json(json.dumps(d["rep"]))})
