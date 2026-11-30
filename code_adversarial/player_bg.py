import json

from seahorse.player.player import Player
from seahorse.utils.serializer import Serializable


class BGPlayer(Player):
    def __init__(self, piece_type: str, name: str = "bob", **kwargs) -> None:
        super().__init__(name, **kwargs)
        self.piece_type = piece_type

    def get_piece_type(self) -> str:
        return self.piece_type

    def to_json(self) -> dict:
        return {i: j for i, j in self.__dict__.items()}

    @classmethod
    def from_json(cls, data) -> Serializable:
        return cls(**json.loads(data))
