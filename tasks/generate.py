"""Generate a deterministic task set from LLM-proposed concepts.

Usage (from the project root):
    python -m tasks.generate --concepts tasks/generated/concepts_llm.json --seed 0 --out tasks/generated/v1

Outputs in --out:
    tasks.jsonl   full records: board, expected moves, evidence, per-move analysis
    manifest.json seed, concepts file hash, per-concept attempt counts
"""

import argparse
import hashlib
import json
import os
import zlib

import numpy as np

from engine.board_ops import canonical_key, valid_moves
from tasks.features import analyze
from tasks.predicates import PREDICATES
from tasks.styles import STYLES, sample

CATEGORIES = {"merge_efficiency", "board_management", "spatial_organization", "long_term_planning"}
CONCEPT_KEYS = {"id", "category", "title", "rationale", "style", "predicate", "count"}


def validate_concepts(spec):
    """Reject anything the LLM made up that the code can't honor."""
    errors = []
    concepts = spec.get("concepts", [])
    ids = [c.get("id") for c in concepts]
    if len(ids) != len(set(ids)):
        errors.append("duplicate concept ids")
    for c in concepts:
        cid = c.get("id", "?")
        missing = CONCEPT_KEYS - c.keys()
        if missing:
            errors.append(f"{cid}: missing {sorted(missing)}")
            continue
        if c["category"] not in CATEGORIES:
            errors.append(f"{cid}: unknown category {c['category']!r}")
        if c["style"].get("name") not in STYLES:
            errors.append(f"{cid}: unknown style {c['style'].get('name')!r}")
        if c["predicate"].get("name") not in PREDICATES:
            errors.append(f"{cid}: unknown predicate {c['predicate'].get('name')!r}")
        if not isinstance(c["count"], int) or c["count"] < 1:
            errors.append(f"{cid}: count must be a positive int")
    total = sum(c.get("count", 0) for c in concepts)
    if "total_tasks" in spec and total != spec["total_tasks"]:
        errors.append(f"counts sum to {total}, expected total_tasks={spec['total_tasks']}")
    if errors:
        raise ValueError("Invalid concepts file:\n  " + "\n  ".join(errors))
    return concepts


def generate_for_concept(concept, master_seed, seen, max_attempts):
    # Seed per concept from its id, so editing one concept doesn't reshuffle the others.
    rng = np.random.default_rng([master_seed, zlib.crc32(concept["id"].encode())])
    predicate = PREDICATES[concept["predicate"]["name"]]
    pparams = concept["predicate"].get("params", {})
    found, attempts = [], 0

    while len(found) < concept["count"] and attempts < max_attempts:
        attempts += 1
        board = sample(concept["style"]["name"], rng, concept["style"].get("params", {}))
        valid = valid_moves(board)
        if len(valid) < 2:
            continue
        key = canonical_key(board)
        if key in seen:
            continue

        analysis = analyze(board)
        result = predicate(board, analysis, **pparams)
        if result is None:
            continue
        expected, evidence = result
        if not expected or set(expected) >= set(valid):
            continue  # must be possible to get it wrong

        seen.add(key)
        found.append({
            "concept_id": concept["id"],
            "category": concept["category"],
            "board": board.tolist(),
            "valid_actions": valid,
            "expected_actions": sorted(expected),
            "evidence": evidence,
            "analysis": {a: x.summary() for a, x in analysis.items()},
            # seed for continuing play from this board in the engine/UI later
            "play_seed": int(rng.integers(2**31)),
        })

    if len(found) < concept["count"]:
        raise RuntimeError(
            f"{concept['id']}: only found {len(found)}/{concept['count']} boards in "
            f"{max_attempts} attempts; loosen its params or style."
        )
    return found, attempts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concepts", default="tasks/generated/concepts_llm.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="tasks/generated/v1")
    p.add_argument("--max-attempts", type=int, default=50_000)
    args = p.parse_args()

    raw = open(args.concepts, "rb").read()
    spec = json.loads(raw)
    concepts = validate_concepts(spec)

    seen, tasks, attempts = set(), [], {}
    for c in concepts:
        found, n = generate_for_concept(c, args.seed, seen, args.max_attempts)
        tasks.extend(found)
        attempts[c["id"]] = n
        print(f"{c['id']:<20} {len(found)} tasks  ({n} candidates sampled)")

    # Shuffle so categories aren't grouped together, then number.
    order = np.random.default_rng(args.seed).permutation(len(tasks))
    tasks = [{"task_id": f"T{i:02d}", **tasks[j]} for i, j in enumerate(order, 1)]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "tasks.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({
            "seed": args.seed,
            "concepts_file": args.concepts,
            "concepts_sha256": hashlib.sha256(raw).hexdigest(),
            "n_tasks": len(tasks),
            "attempts_per_concept": attempts,
        }, f, indent=2)

    print(f"\nwrote {len(tasks)} tasks to {args.out}/")


if __name__ == "__main__":
    main()
