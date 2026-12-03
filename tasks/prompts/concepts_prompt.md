# Prompt: propose 2048 task concepts

You are designing training and evaluation tasks for an agent that plays 2048
on a 4x4 board. A task shows the agent one board position and asks for the
best move (UP, DOWN, LEFT, RIGHT). You do NOT write boards. You write
*concepts*; deterministic code samples boards for each concept and keeps only
boards that provably fit it.

## Strategies the tasks must teach

1. merge_efficiency: combine tiles and avoid wasted moves.
2. board_management: preserve empty cells and available moves.
3. spatial_organization: keep the largest tile in a corner with descending
   neighbors.
4. long_term_planning: avoid greedy moves that create traps; set up future
   merges.

## Building blocks you may use (nothing else exists)

Board styles (`style.name`, with optional `style.params`):
- `random`: tiles scattered uniformly.
  params: min_tiles (int, 1-16), max_tiles (int, 1-16), max_exp (int, tiles
  up to 2^max_exp), decay (0-1, lower = more small tiles).
- `cornered`: largest tile in a corner with a mostly descending snake chain,
  plus small random tiles, randomly rotated/reflected.
  params: chain_len [min, max], top_exp [min, max], gap_prob (0-1, chance a
  chain link skips a level), extra_tiles [min, max], extra_max_exp (int).

Predicates (`predicate.name`, with optional `predicate.params`) decide if a
board fits and which move(s) are correct:
Note: opposite moves (LEFT/RIGHT, UP/DOWN) merge the same pairs, so merge-
and space-based predicates often expect two moves (e.g. LEFT and RIGHT).

- `best_merge` (min_reward, require_wasted): one move collects the most merge
  value; optionally some moves merge nothing.
- `merge_chain` (min_merges): one move performs the most merges at once.
- `max_space` (max_empty_before, min_gap): crowded board; one safe move frees
  the most cells.
- `avoid_deadend` (require_greedy_risky): some moves can lose to an unlucky
  spawn; optionally the greediest move is one of them. A merging move can
  only be risky on a completely full board, so with require_greedy_risky use
  `random` with min_tiles >= 15 and max_tiles = 16.
- `keep_corner` (require_greedy_breaks): some moves pull the max tile out of
  its corner; optionally the greediest move does.
- `best_structure` (min_gap): among corner-keeping moves, one leaves the most
  monotone board.
- `greedy_trap` (min_gap, tolerance): the biggest immediate merge scores
  clearly worse under a 2-ply lookahead.
- `setup_merge` (min_next_reward): no move merges now; one move guarantees the
  best merge next turn.

## Output

Return ONLY a JSON object:

```json
{
  "total_tasks": 25,
  "concepts": [
    {
      "id": "kebab-case-unique-id",
      "category": "merge_efficiency | board_management | spatial_organization | long_term_planning",
      "title": "short human-readable name",
      "rationale": "1-2 sentences: what skill this isolates and why it matters for the agent",
      "style": {"name": "...", "params": {}},
      "predicate": {"name": "...", "params": {}},
      "count": 3
    }
  ]
}
```

Requirements:
- counts sum to {total_tasks}; every category gets at least 5 tasks.
- Concepts within a category must test genuinely different situations
  (different predicate, or clearly different board style/params), not
  re-skins of one idea.
- Choose style params that make the predicate plausible (e.g. crowded boards
  for space/dead-end concepts, cornered boards for corner concepts).
- Prefer concepts where the wrong answer is tempting; trivial tasks teach
  nothing.
