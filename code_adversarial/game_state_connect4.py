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


class GameStateConnect4(GameState):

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
        for col in range(d[1]):
            for row in reversed(range(d[0])):
                if not current_rep.get_env().get((row, col)):
                    copy_b = copy.copy(b)
                    copy_b[(row, col)] = Piece(piece_type=next_player.get_piece_type(), owner=next_player)
                    new_board = BGBoard(copy_b, d)
                    yield StatefulAction(
                        self,
                        GameStateConnect4(
                            self.compute_scores(new_board),
                            self.compute_next_player(),
                            self.players,
                            new_board,
                        ),
                    )
                    break

    def generate_possible_stateless_actions(self) -> Generator[StatelessAction, None, None]:
        current_rep = self.get_rep()
        d = current_rep.get_dimensions()
        next_player = self.get_active_player()
        for col in range(d[1]):
            for row in reversed(range(d[0])):
                if not current_rep.get_env().get((row, col)):
                    yield StatelessAction(
                        {"position": (row, col), "piece_type": next_player.get_piece_type()},
                    )
                    break

    def apply_action(self, action: StatelessAction) -> GameState:
        (row, col) = action.data["position"]
        piece_type = action.data["piece_type"]
        current_rep = self.get_rep()
        b = current_rep.get_env()
        d = current_rep.get_dimensions()
        next_player = self.get_active_player()
        copy_b = copy.copy(b)
        copy_b[(row, col)] = Piece(piece_type=piece_type, owner=next_player)
        new_board = BGBoard(copy_b, d)
        return GameStateConnect4(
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
        env = representation.get_env()
        rows, cols = representation.get_dimensions()

        def check_line(start, direction, player_id):
            count = 0
            x, y = start
            dx, dy = direction
            while 0 <= x < rows and 0 <= y < cols and env.get((x, y)) and env[(x, y)].get_owner_id() == player_id:
                count += 1
                if count == 4:
                    return True
                x += dx
                y += dy
            return False

        for player in self.players:
            player_id = player.get_id()
            for row in range(rows):
                for col in range(cols):
                    if env.get((row, col)) and env[(row, col)].get_owner_id() == player_id:
                        if (check_line((row, col), (1, 0), player_id) or
                                check_line((row, col), (0, 1), player_id) or
                                check_line((row, col), (1, 1), player_id) or
                                check_line((row, col), (1, -1), player_id)):
                            scores[player_id] = 1.0
                            scores[next(iter(set(self.players) - {player})).get_id()] = -1.0
                            return scores
        return scores

    def has_won(self) -> bool:
        return any(score > 0.0 for score in self.scores.values())

    def __str__(self) -> str:
        if not self.is_done():
            return super().__str__()
        return "The game is finished!"

    def to_json(self) -> dict:
        return {i: j for i, j in self.__dict__.items() if not i.startswith('_')}

    @classmethod
    def from_json(cls, data: str, *, next_player: Optional[BGPlayer] = None) -> Serializable:
        d = json.loads(data)
        return cls(**{**d, "scores": {int(k): v for k, v in d["scores"].items()},
                      "players": [BGPlayer.from_json(json.dumps(x)) if not isinstance(x, str) else next_player for x in d["players"]],
                      "active_player": next_player, "rep": BGBoard.from_json(json.dumps(d["rep"]))})
