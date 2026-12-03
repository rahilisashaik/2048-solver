"""Predicates decide whether a board is a valid instance of a concept, and
which moves are the expected answers.

Each predicate takes (board, analysis, **params) and returns either None
(board rejected) or (expected_actions, evidence). evidence is a small dict
explaining why, stored with the task for auditing.

Global rule enforced by the generator, not here: at least two valid moves,
and at least one valid move that is NOT expected (so the task can be failed).
"""

import numpy as np

from tasks.features import max_corner


def _valid(analysis):
    return {a: x for a, x in analysis.items() if x.valid}


def _top_set(scores, min_gap=0.0):
    """Moves tied for the highest score, if they beat every other move by
    >= min_gap (and by > 0 when min_gap is 0). Ties are expected: opposite
    moves (LEFT/RIGHT, UP/DOWN) merge the same pairs, so they usually share
    merge reward and empty-cell count."""
    if not scores:
        return None
    top = max(scores.values())
    best = sorted(a for a, v in scores.items() if v == top)
    rest = [v for a, v in scores.items() if v != top]
    if not rest or top - max(rest) < max(min_gap, 1e-9):
        return None
    return best


def _greedy(valid):
    """Moves tied for the largest immediate merge reward (> 0), or []."""
    rewards = {a: x.merge_reward for a, x in valid.items()}
    g = _top_set(rewards)
    return g if g and rewards[g[0]] > 0 else []


# ---- merge efficiency -----------------------------------------------------

def best_merge(board, analysis, min_reward=8, require_wasted=True):
    """One move clearly collects the most merge value; others waste the turn."""
    valid = _valid(analysis)
    rewards = {a: x.merge_reward for a, x in valid.items()}
    best = _top_set(rewards)
    if not best or rewards[best[0]] < min_reward:
        return None
    if require_wasted and not any(r == 0 for r in rewards.values()):
        return None
    return best, {"merge_rewards": rewards}


def merge_chain(board, analysis, min_merges=2):
    """One move performs several merges at once; others perform fewer."""
    valid = _valid(analysis)
    merges = {a: x.n_merges for a, x in valid.items()}
    best = _top_set(merges)
    if not best or merges[best[0]] < min_merges:
        return None
    return best, {"n_merges": merges}


# ---- board management -----------------------------------------------------

def max_space(board, analysis, max_empty_before=3, min_gap=1):
    """Crowded board; one safe move frees clearly more cells than the rest."""
    if int(np.sum(board == 0)) > max_empty_before:
        return None
    valid = _valid(analysis)
    empties = {a: x.empty_after for a, x in valid.items()}
    best = _top_set(empties, min_gap)
    if not best:
        return None
    best = [a for a in best if valid[a].worst_mobility > 0]
    if not best:
        return None
    return best, {"empty_after": empties,
                  "worst_mobility": {a: x.worst_mobility for a, x in valid.items()}}


def avoid_deadend(board, analysis, require_greedy_risky=True):
    """Some moves can lose the game to an unlucky spawn; others cannot."""
    valid = _valid(analysis)
    mobility = {a: x.worst_mobility for a, x in valid.items()}
    safe = [a for a, m in mobility.items() if m > 0]
    risky = [a for a, m in mobility.items() if m == 0]
    if not safe or not risky:
        return None
    if require_greedy_risky and not set(_greedy(valid)) & set(risky):
        return None
    return safe, {"worst_mobility": mobility, "greedy": _greedy(valid)}


# ---- spatial organization -------------------------------------------------

def keep_corner(board, analysis, require_greedy_breaks=True):
    """Max tile sits in a corner; some moves pull it out, including the
    tempting one. Expected: any move that keeps it in that corner."""
    corner = max_corner(board)
    if corner is None:
        return None
    valid = _valid(analysis)
    keeps = {a: max_corner(x.after) == corner for a, x in valid.items()}
    keepers = [a for a, k in keeps.items() if k]
    breakers = [a for a, k in keeps.items() if not k]
    if not keepers or not breakers:
        return None
    if require_greedy_breaks and not set(_greedy(valid)) & set(breakers):
        return None
    return keepers, {"keeps_corner": keeps, "greedy": _greedy(valid)}


def best_structure(board, analysis, min_gap=1.0):
    """Among moves that keep the max tile in its corner, one clearly leaves
    the most monotone (descending) board."""
    corner = max_corner(board)
    if corner is None:
        return None
    valid = _valid(analysis)
    keepers = {a: x for a, x in valid.items() if max_corner(x.after) == corner}
    if len(keepers) < 2:
        return None
    mono = {a: round(x.monotonicity_after, 2) for a, x in keepers.items()}
    best = _top_set(mono, min_gap)
    if not best:
        return None
    return best, {"monotonicity_after": mono}


# ---- long-term planning ---------------------------------------------------

def greedy_trap(board, analysis, min_gap=2.0, tolerance=0.5):
    """Every move tied for the biggest immediate merge is clearly worse
    after looking ahead."""
    valid = _valid(analysis)
    greedy = _greedy(valid)
    if not greedy:
        return None
    look = {a: round(x.lookahead, 2) for a, x in valid.items()}
    top = max(look.values())
    if top - max(look[g] for g in greedy) < min_gap:
        return None
    expected = [a for a, v in look.items() if v >= top - tolerance]
    return expected, {"lookahead": look, "greedy": greedy}


def setup_merge(board, analysis, min_next_reward=4):
    """No move merges now; one move guarantees the best merge next turn."""
    valid = _valid(analysis)
    if any(x.merge_reward > 0 for x in valid.values()):
        return None
    nxt = {a: x.next_best_merge for a, x in valid.items()}
    best = _top_set(nxt)
    if not best or nxt[best[0]] < min_next_reward:
        return None
    return best, {"next_best_merge_worst_case": nxt}


PREDICATES = {
    "best_merge": best_merge,
    "merge_chain": merge_chain,
    "max_space": max_space,
    "avoid_deadend": avoid_deadend,
    "keep_corner": keep_corner,
    "best_structure": best_structure,
    "greedy_trap": greedy_trap,
    "setup_merge": setup_merge,
}
