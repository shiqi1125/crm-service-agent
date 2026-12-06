"""Convert CRMArena questions into answer-graded CRM tasks.

CRMArena tasks ask an agent questions about a Salesforce org (case
routing, handle time, policy checks, knowledge questions). The question
types that this mock CRM can answer from its own data are converted:
knowledge questions are answered from help articles, and policy-violation
questions from the policies table. The org's knowledge articles are loaded
into the seed so the agent searches the same text.

Each converted task carries the gold answer; the harness grades it by
normalized match against the agent's final replies.

    python -m eval.adapters.crmarena --data crmarena.jsonl --knowledge knowledge.jsonl \
        --out eval/tasks/crmarena.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SUPPORTED = {"knowledge_qa", "policy_violation_identification"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_from_hub(name: str, config: str | None, split: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(name, config, split=split)
    return [dict(r) for r in ds]


def build_seed(articles: list[dict]) -> dict:
    kb = []
    for a in articles:
        aid = str(a.get("Id") or a.get("id"))
        title = a.get("Title") or a.get("title") or aid
        body = a.get("FAQ_Answer__c") or a.get("Summary") or a.get("body") or ""
        kb.append([f"kb_{aid}", title, body, ["crmarena"]])
    return {"customers": [], "orders": [], "order_items": [], "kb_articles": kb, "policies": []}


def convert(rows: list[dict], seed_path: Path) -> tuple[list[dict], Counter]:
    out, skipped = [], Counter()
    for r in rows:
        task_type = r.get("task")
        if task_type not in SUPPORTED:
            skipped[task_type] += 1
            continue
        answer = r.get("answer")
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        out.append({
            "id": f"crmarena-{r.get('idx', len(out))}",
            "domain": f"crmarena/{task_type}",
            "seed": f"file:{seed_path}",
            "user_goal": ("You are a customer. Ask the agent exactly this and accept its answer: "
                          + r["query"]),
            "goal_state": {},
            "expected_answer": str(answer),
            "must_not_call": ["issue_refund", "cancel_order", "update_order_address"],
        })
    return out, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="CRMArena tasks exported as JSONL")
    src.add_argument("--hub", default=None, help="Hugging Face dataset name, e.g. Salesforce/CRMArena")
    ap.add_argument("--hub-config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--knowledge", type=Path, required=True, help="knowledge articles exported as JSONL")
    ap.add_argument("--out", type=Path, default=Path("eval/tasks/crmarena.jsonl"))
    args = ap.parse_args()

    rows = load_jsonl(args.data) if args.data else load_from_hub(args.hub, args.hub_config, args.split)
    seed_path = args.out.with_suffix(".seed.json")
    seed_path.write_text(json.dumps(build_seed(load_jsonl(args.knowledge))))
    tasks, skipped = convert(rows, seed_path)
    args.out.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"converted {len(tasks)}/{len(rows)} tasks -> {args.out}")
    for name, n in skipped.most_common():
        print(f"  skipped {n:>3}  {name}")


if __name__ == "__main__":
    main()
