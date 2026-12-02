
import numpy as np


class BoardGenerator:
    ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.board = np.zeros((4, 4), dtype=np.int64)
        self.score = 0
        self.done = False

        self._seed_tiles()
        self._seed_tiles()

        return self.get_state()

    def get_state(self):
        return self.board.copy()

    def _seed_tiles(self):
        empty = np.argwhere(self.board == 0)

        if len(empty) == 0:
            return

        idx = self.rng.integers(len(empty))
        row, col = empty[idx]

        tile = 2 if self.rng.random() < 0.9 else 4

        self.board[row, col] = tile

    def _compress_and_merge(self, line):
        values = [x for x in line if x != 0]

        merged = []
        reward = 0
        i = 0

        while i < len(values):
            if (
                i + 1 < len(values)
                and values[i] == values[i + 1]
            ):
                new_value = values[i] * 2
                merged.append(new_value)
                reward += new_value
                i += 2
            else:
                merged.append(values[i])
                i += 1

        merged += [0] * (4 - len(merged))

        return np.array(merged), reward

    def handle_move(self, direction):
        if direction not in self.ACTIONS:
            raise ValueError(f"Invalid action: {direction}")

        if self.done:
            return {
                "valid": False,
                "reward": 0,
                "score": self.score,
                "board": self.get_state(),
                "done": True,
            }

        old_board = self.board.copy()
        total_reward = 0

        if direction == "LEFT":
            for row in range(4):
                new_row, reward = self._compress_and_merge(
                    self.board[row]
                )
                self.board[row] = new_row
                total_reward += reward

        elif direction == "RIGHT":
            for row in range(4):
                new_row, reward = self._compress_and_merge(
                    self.board[row][::-1]
                )
                self.board[row] = new_row[::-1]
                total_reward += reward

        elif direction == "UP":
            transposed = self.board.T.copy()

            for row in range(4):
                new_row, reward = self._compress_and_merge(
                    transposed[row]
                )
                transposed[row] = new_row
                total_reward += reward

            self.board = transposed.T.copy()

        elif direction == "DOWN":
            transposed = self.board.T.copy()

            for row in range(4):
                new_row, reward = self._compress_and_merge(
                    transposed[row][::-1]
                )
                transposed[row] = new_row[::-1]
                total_reward += reward

            self.board = transposed.T.copy()
        valid = not np.array_equal(old_board, self.board)

        if valid:
            self._seed_tiles()
            self.score += total_reward

        self.done = self.is_game_over()

        return {
            "valid": valid,
            "reward": total_reward,
            "score": self.score,
            "board": self.get_state(),
            "done": self.done,
        }

    def is_game_over(self):
        if np.any(self.board == 0):
            return False

        if np.any(self.board[:, :-1] == self.board[:, 1:]):
            return False

        if np.any(self.board[:-1, :] == self.board[1:, :]):
            return False

        return True

    def step(self, action):
        result = self.handle_move(action)

        return (
            result["board"],
            result["reward"],
            result["done"],
            result,
        )
