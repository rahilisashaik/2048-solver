"""Seeded board samplers. Each style takes an rng plus params and returns a
4x4 int64 board. Styles only shape the distribution of candidates; whether a
board is a valid task is decided by the concept's predicate.
"""

import numpy as np

from engine.board_ops import symmetries


def _random_exponents(rng, n, max_exp, decay):
    exps = np.arange(1, max_exp + 1)
    p = decay ** (exps - 1)
    return rng.choice(exps, size=n, p=p / p.sum())


def random_board(rng, min_tiles=6, max_tiles=12, max_exp=7, decay=0.6):
    """Tiles scattered uniformly; small values more common than large."""
    n = int(rng.integers(min_tiles, max_tiles + 1))
    board = np.zeros(16, dtype=np.int64)
    cells = rng.choice(16, size=n, replace=False)
    board[cells] = 2 ** _random_exponents(rng, n, max_exp, decay)
    return board.reshape(4, 4)


# Snake order starting at the top-left corner: row 0 left->right, row 1 right->left, ...
_SNAKE = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0),
          (2, 0), (2, 1), (2, 2), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0)]


def cornered_board(rng, chain_len=(3, 6), top_exp=(7, 10), gap_prob=0.25,
                   extra_tiles=(3, 7), extra_max_exp=4):
    """Large tile in a corner with a mostly descending chain along a snake
    path, plus small random tiles elsewhere. Randomly rotated/reflected."""
    board = np.zeros((4, 4), dtype=np.int64)
    length = int(rng.integers(chain_len[0], chain_len[1] + 1))
    exp = int(rng.integers(top_exp[0], top_exp[1] + 1))
    for r, c in _SNAKE[:length]:
        board[r, c] = 2 ** exp
        # usually step down by one; sometimes skip a level (an imperfect chain)
        exp -= 2 if rng.random() < gap_prob else 1
        if exp < 1:
            break

    free = np.argwhere(board == 0)
    n_extra = min(len(free), int(rng.integers(extra_tiles[0], extra_tiles[1] + 1)))
    for i in rng.choice(len(free), size=n_extra, replace=False):
        r, c = free[i]
        board[r, c] = 2 ** int(rng.integers(1, extra_max_exp + 1))

    sym = symmetries(board)
    return np.ascontiguousarray(sym[int(rng.integers(len(sym)))])


STYLES = {
    "random": random_board,
    "cornered": cornered_board,
}


def sample(style, rng, params):
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}; available: {sorted(STYLES)}")
    kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    return STYLES[style](rng, **kwargs)
