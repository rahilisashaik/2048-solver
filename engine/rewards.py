import numpy as np


class RewardCalculator:
    def __init__(
        self,
        log_merge=False,
        invalid_penalty=0.0,
        empty_weight=0.0,
        game_over_penalty=0.0,
    ):
        self.log_merge = log_merge
        self.invalid_penalty = invalid_penalty
        self.empty_weight = empty_weight
        self.game_over_penalty = game_over_penalty

    def calculate(self, board, move):
        valid = move["valid"]
        merge = move["reward"] if valid else 0
        next_board = move["board"]

        breakdown = {
            "merge": float(np.log2(1 + merge)) if self.log_merge else float(merge),
            "invalid": -self.invalid_penalty if not valid else 0.0,
            "empty": self.empty_weight * int(np.sum(next_board == 0)) if valid else 0.0,
            "game_over": -self.game_over_penalty if move["done"] else 0.0,
        }
        val = sum(breakdown.values())
        return val, breakdown
