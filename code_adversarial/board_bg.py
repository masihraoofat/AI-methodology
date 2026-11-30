import json

from seahorse.game.game_layout.board import Board, Piece
from seahorse.utils.serializer import Serializable


class BGBoard(Board):
    def __init__(self, env: dict[tuple[int], Piece], dim: list[int]) -> None:
        super().__init__(env, dim)

    def __str__(self) -> str:
        # seahorse 1.2.6 compares a cell to -1 inside Board.__str__.
        # Piece.__eq__ rejects anything that is not a Piece, so a filled
        # cell raises ValueError. Print from the env directly instead.
        dim = self.get_dimensions()
        env = self.get_env()
        to_print = ""
        for i in range(dim[0]):
            for j in range(dim[1]):
                piece = env.get((i, j))
                if isinstance(piece, Piece):
                    to_print += str(piece.get_type()) + " "
                else:
                    to_print += "_ "
            to_print += "\n"
        return to_print

    def to_json(self) -> dict:
        return {"env": {str(x): y for x, y in self.env.items()}, "dim": self.dimensions}

    @classmethod
    def from_json(cls, data) -> Serializable:
        d = json.loads(data)
        dd = json.loads(data)
        for x, y in d["env"].items():
            del dd["env"][x]
            dd["env"][eval(x)] = Piece.from_json(json.dumps(y))
        return cls(**dd)
