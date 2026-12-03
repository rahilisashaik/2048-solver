"""Pure board functions: no state, no RNG. Used for analysis and search
(task generation, lookahead), where mutating a Game is not acceptable.

Mechanics match BoardGenerator exactly (verified in tests).
"""

import numpy as np

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")

# Transform each action into a LEFT move, and back.
_TO_LEFT = {
    "LEFT": lambda b: b,
    "RIGHT": lambda b: b[:, ::-1],
    "UP": lambda b: b.T,
    "DOWN": lambda b: b.T[:, ::-1],
}
_FROM_LEFT = {
    "LEFT": lambda b: b,
    "RIGHT": lambda b: b[:, ::-1],
    "UP": lambda b: b.T,
    "DOWN": lambda b: b[:, ::-1].T,
}


def _merge_line_left(line):
    values = [int(x) for x in line if x != 0]
    out, reward, merges, i = [], 0, 0, 0
    while i < len(values):
        if i + 1 < len(values) and values[i] == values[i + 1]:
            out.append(values[i] * 2)
            reward += values[i] * 2
            merges += 1
            i += 2
        else:
            out.append(values[i])
            i += 1
    return out + [0] * (len(line) - len(out)), reward, merges


def apply_move(board, action):
    """Returns (new_board, merge_reward, n_merges, changed). Does not spawn."""
    left = _TO_LEFT[action](np.asarray(board))
    rows, reward, merges = [], 0, 0
    for line in left:
        new_line, r, m = _merge_line_left(line)
        rows.append(new_line)
        reward += r
        merges += m
    new = np.ascontiguousarray(_FROM_LEFT[action](np.array(rows, dtype=np.int64)))
    return new, reward, merges, not np.array_equal(new, board)


def valid_moves(board):
    return [a for a in ACTIONS if apply_move(board, a)[3]]


def spawn_outcomes(board):
    """All (probability, board) results of one random tile spawn."""
    empty = np.argwhere(board == 0)
    if len(empty) == 0:
        return [(1.0, board)]
    p = 1.0 / len(empty)
    out = []
    for r, c in empty:
        for tile, tp in ((2, 0.9), (4, 0.1)):
            b = board.copy()
            b[r, c] = tile
            out.append((p * tp, b))
    return out


def symmetries(board):
    """The 8 rotations/reflections of a board."""
    b = np.asarray(board)
    out = []
    for k in range(4):
        r = np.rot90(b, k)
        out.append(r)
        out.append(r[:, ::-1])
    return out


def canonical_key(board):
    """Same key for boards that are rotations/reflections of each other."""
    return min(tuple(s.flatten().tolist()) for s in symmetries(board))
