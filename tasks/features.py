"""Deterministic per-action analysis of a board.

For each action we compute what it does now (merges, space, corner) and what
it risks next (worst-case mobility after a spawn, 2-ply lookahead value).
Predicates use these to decide whether a board fits a concept and which
moves are the expected answers.
"""

from functools import cached_property

import numpy as np

from engine.board_ops import ACTIONS, apply_move, spawn_outcomes, valid_moves

CORNERS = ((0, 0), (0, 3), (3, 0), (3, 3))
DEAD = -1_000.0


def log2_board(board):
    out = np.zeros(board.shape, dtype=np.float64)
    nz = board > 0
    out[nz] = np.log2(board[nz])
    return out


def max_in_corner(board):
    m = board.max()
    return any(board[r, c] == m for r, c in CORNERS)


def max_corner(board):
    """The corner holding the max tile, or None."""
    m = board.max()
    for rc in CORNERS:
        if board[rc] == m:
            return rc
    return None


def monotonicity(board):
    """<= 0. 0 means every row and column is monotone (in log2 space)."""
    lb = log2_board(board)
    score = 0.0
    for lines in (lb, lb.T):
        for line in lines:
            d = np.diff(line)
            score -= min(np.clip(d, 0, None).sum(), np.clip(-d, 0, None).sum())
    return score


def adjacent_pairs(board):
    """Number of adjacent equal non-zero tiles (merge opportunities)."""
    h = (board[:, :-1] == board[:, 1:]) & (board[:, :-1] != 0)
    v = (board[:-1, :] == board[1:, :]) & (board[:-1, :] != 0)
    return int(h.sum() + v.sum())


def heuristic(board):
    """Reference board evaluation. Not an oracle; just a consistent yardstick."""
    return (
        2.7 * int(np.sum(board == 0))
        + 1.0 * monotonicity(board)
        + 1.0 * adjacent_pairs(board)
        + (3.0 if max_in_corner(board) else 0.0)
    )


class ActionAnalysis:
    """What one action does to a board. Expensive fields are computed lazily."""

    def __init__(self, board, action):
        self.board = board
        self.action = action
        self.after, self.merge_reward, self.n_merges, self.valid = apply_move(board, action)

    @property
    def empty_after(self):
        return int(np.sum(self.after == 0))

    @property
    def max_in_corner_after(self):
        return max_in_corner(self.after)

    @property
    def monotonicity_after(self):
        return monotonicity(self.after)

    @cached_property
    def worst_mobility(self):
        """Fewest valid moves left over all possible spawns. 0 = can lose."""
        return min(len(valid_moves(b)) for _, b in spawn_outcomes(self.after))

    @cached_property
    def next_best_merge(self):
        """Best merge reward available on the following turn, worst case over spawns."""
        return min(
            max((apply_move(b, a)[1] for a in ACTIONS), default=0)
            for _, b in spawn_outcomes(self.after)
        )

    @cached_property
    def lookahead(self):
        """Expectimax value: this move, every spawn, best reply, heuristic."""
        total = 0.0
        for p, b in spawn_outcomes(self.after):
            replies = [apply_move(b, a) for a in ACTIONS]
            vals = [heuristic(nb) for nb, _, _, ch in replies if ch]
            total += p * (max(vals) if vals else DEAD)
        return total

    def summary(self):
        if not self.valid:
            return {"valid": False}
        return {
            "valid": True,
            "merge_reward": int(self.merge_reward),
            "n_merges": int(self.n_merges),
            "empty_after": self.empty_after,
            "worst_mobility": self.worst_mobility,
            "max_in_corner_after": bool(self.max_in_corner_after),
            "monotonicity_after": round(self.monotonicity_after, 2),
            "lookahead": round(self.lookahead, 2),
        }


def analyze(board):
    return {a: ActionAnalysis(board, a) for a in ACTIONS}
