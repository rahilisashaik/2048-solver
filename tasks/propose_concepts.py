"""Ask Claude to propose task concepts, validate them, and write a concepts file.

Usage (from the project root):
    python -m tasks.propose_concepts
    python -m tasks.propose_concepts --total 25 --out tasks/generated/concepts_llm.json

Then generate boards from the result:
    python -m tasks.generate --concepts tasks/generated/concepts_llm.json --out tasks/generated/llm_v1

Needs the anthropic SDK (python -m pip install anthropic) and credentials:
ANTHROPIC_API_KEY, or a profile from `ant auth login`.

Writes to tasks/generated/concepts_llm.json by default so it never overwrites the
hand-authored concepts.json.
"""

import argparse
import datetime
import hashlib
import json
import sys

import anthropic

from tasks.generate import CATEGORIES, validate_concepts
from tasks.predicates import PREDICATES
from tasks.styles import STYLES

MODEL = "claude-haiku-5-5"


def concept_schema():
    """JSON schema for structured output. Style and predicate names are
    enums built from the code's registries, so the model can't invent one.
    params are free-form per style/predicate, so they travel as a JSON string
    (strict schemas don't allow open-ended objects) and are parsed after."""
    ref = {"type": "object", "properties": {
        "name": {"type": "string"},
        "params_json": {"type": "string", "description": "JSON object of params, e.g. {\"min_tiles\": 8}"},
    }, "required": ["name", "params_json"], "additionalProperties": False}
    style = json.loads(json.dumps(ref))
    style["properties"]["name"]["enum"] = sorted(STYLES)
    predicate = json.loads(json.dumps(ref))
    predicate["properties"]["name"]["enum"] = sorted(PREDICATES)

    concept = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "category": {"type": "string", "enum": sorted(CATEGORIES)},
            "title": {"type": "string"},
            "rationale": {"type": "string"},
            "style": style,
            "predicate": predicate,
            "count": {"type": "integer"},
        },
        "required": ["id", "category", "title", "rationale", "style", "predicate", "count"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "total_tasks": {"type": "integer"},
            "concepts": {"type": "array", "items": concept},
        },
        "required": ["total_tasks", "concepts"],
        "additionalProperties": False,
    }


def to_concepts_file(data):
    """Turn the schema's params_json strings back into params objects."""
    for c in data["concepts"]:
        for key in ("style", "predicate"):
            raw = c[key].pop("params_json") or "{}"
            try:
                c[key]["params"] = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"{c['id']}: {key}.params_json is not valid JSON: {raw!r}") from e
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="tasks/prompts/concepts_prompt.md")
    p.add_argument("--out", default="tasks/generated/concepts_llm.json")
    p.add_argument("--total", type=int, default=25)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    args = p.parse_args()

    prompt_text = open(args.prompt).read().replace("{total_tasks}", str(args.total))
    prompt_text += f"\n\nProduce exactly {args.total} tasks in total (total_tasks = {args.total})."

    client = anthropic.Anthropic()
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            output_config={
                "effort": args.effort,
                "format": {"type": "json_schema", "schema": concept_schema()},
            },
            # If the request is declined by a safety classifier, the API reruns it on
            # a fallback model in the same call instead of just stopping.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt_text}],
        ) as stream:
            response = stream.get_final_message()
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed: set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited; try again shortly.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APITimeoutError:
        sys.exit("Request timed out (the API was reachable but did not finish in time).")
    except anthropic.APIConnectionError as e:
        cause = e.__cause__
        detail = f"{type(cause).__name__}: {cause}" if cause else str(e)
        sys.exit(f"Could not reach the API. Underlying error: {detail}")

    if response.stop_reason == "refusal":
        sys.exit(f"Request was declined (message id {response.id}).")
    if response.stop_reason == "max_tokens":
        sys.exit("Response hit max_tokens before finishing; raise max_tokens and retry.")

    text = next(b.text for b in response.content if b.type == "text")
    data = to_concepts_file(json.loads(text))
    data["source"] = {
        "model": response.model,
        "message_id": response.id,
        "prompt_file": args.prompt,
        "prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "effort": args.effort,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "usage": {"input_tokens": response.usage.input_tokens,
                  "output_tokens": response.usage.output_tokens},
    }

    try:
        validate_concepts(data)
    except ValueError as e:
        bad = args.out.replace(".json", ".rejected.json")
        with open(bad, "w") as f:
            json.dump(data, f, indent=2)
        sys.exit(f"{e}\nRaw response saved to {bad} for inspection.")

    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {len(data['concepts'])} concepts ({sum(c['count'] for c in data['concepts'])} tasks) "
          f"to {args.out}")
    print(f"model {response.model}, message {response.id}, "
          f"tokens in/out {response.usage.input_tokens}/{response.usage.output_tokens}")


if __name__ == "__main__":
    main()
