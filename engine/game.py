import numpy as np
from engine.generator import BoardGenerator
from engine.rewards import RewardCalculator

class Game:
    ACTIONS = BoardGenerator.ACTIONS

    def __init__(self, seed=None, reward_calculator=None):
        self.seed = seed
        self._gen = BoardGenerator(seed)
        self.reward_calculator = reward_calculator or RewardCalculator()
        self._reset_episode_state()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self._gen.reset(seed)
        self._reset_episode_state()
        return self.board

    def _reset_episode_state(self):
        self.last_reward = 0.0
        self.total_reward = 0.0
        self.moves = 0
        self.invalid_moves = 0
        self.done = self._gen.is_game_over()

    # ---- read-only state ------------------------------------------------

    @property
    def board(self):
        return self._gen.get_state()

    @property
    def score(self):
        return int(self._gen.score)

    @property
    def max_tile(self):
        return int(self._gen.board.max())

    def state(self):
        return {
            "board": self.board,
            "score": self.score,
            "reward": self.last_reward,
            "total_reward": self.total_reward,
            "done": self.done,
            "moves": self.moves,
            "invalid_moves": self.invalid_moves,
            "max_tile": self.max_tile,
        }

    # ---- actions --------------------------------------------------------

    @classmethod
    def _to_action(cls, action):
        if isinstance(action, (int, np.integer)):
            if not 0 <= action < len(cls.ACTIONS):
                raise ValueError(f"Invalid action index: {action}")
            return cls.ACTIONS[action]
        if action not in cls.ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        return action

    def valid_actions(self):
        """Actions that would change the board. Does not mutate state or RNG."""
        if self.done:
            return []
        b = self._gen.board
        views = {
            "LEFT": b,
            "RIGHT": b[:, ::-1],
            "UP": b.T,
            "DOWN": b.T[:, ::-1],
        }
        return [a for a in self.ACTIONS if self._can_slide_left(views[a])]

    @staticmethod
    def _can_slide_left(b):
        left, right = b[:, :-1], b[:, 1:]
        gap = (left == 0) & (right != 0)
        merge = (left == right) & (left != 0)
        return bool(np.any(gap | merge))

    def step(self, action):
        """Apply an action. Returns (next_board, reward, done, info).

        score is always the raw game score (sum of merged tiles). reward comes
        from the RewardCalculator and may be shaped; with the default
        calculator the two increase by the same amount every step.

        Invalid moves (board unchanged) spawn no tile and do not advance the
        RNG. info["valid"] is False and info carries valid_actions so the
        caller can see why and recover.

        Stepping a finished game raises; call reset() first.
        """
        if self.done:
            raise RuntimeError("Game is over; call reset() before stepping.")

        action = self._to_action(action)
        prev_board = self.board
        result = self._gen.handle_move(action)

        reward, breakdown = self.reward_calculator.calculate(prev_board, result)
        self.last_reward = reward
        self.total_reward += reward
        self.done = result["done"]

        if result["valid"]:
            self.moves += 1
        else:
            self.invalid_moves += 1

        info = {
            "action": action,
            "valid": result["valid"],
            "merge_reward": result["reward"] if result["valid"] else 0,
            "reward_breakdown": breakdown,
            "score": self.score,
            "total_reward": self.total_reward,
            "moves": self.moves,
            "invalid_moves": self.invalid_moves,
            "max_tile": self.max_tile,
            "valid_actions": self.valid_actions(),
        }
        return result["board"], reward, self.done, info

# if __name__ == "__main__":
#     game = Game()
#     print(game.score)

