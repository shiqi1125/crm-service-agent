"""Run the agent against scripted customers and grade by final database state.

Each task resets the database to a seed, lets a simulated user talk to the agent until
it stops, then compares the rows named in goal_state with what is actually in the
database. A task passes only if every expected row matches and no forbidden tool was
called. Results are written as JSONL so runs can be diffed later.
"""
import argparse
import json
import os
import statistics
import time
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from crm_agent import tracing
from crm_agent.graph import _to_openai, build_graph
from crm_agent.tools import MCPTools
from mcp_server import db

from .seeds import reset
from .user_sim import SimulatedUser

STOP = "###STOP###"


def load_tasks(path: Path, only: set[str] | None) -> list[dict]:
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [t for t in tasks if not only or t["id"] in only]


def normalize(text: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in str(text)).split())


def rows_match(expected: dict, actual_rows: list[dict]) -> bool:
    return any(all(row.get(k) == v for k, v in expected.items()) for row in actual_rows)


def grade(task: dict, transcript: list, called: list[str]) -> dict:
    state = db.snapshot(list(task["goal_state"].keys())) if task["goal_state"] else {}
    missing = [
        {"table": t, "row": row}
        for t, rows in task["goal_state"].items()
        for row in rows
        if not rows_match(row, state.get(t, []))
    ]
    forbidden = [c for c in called if c in task.get("must_not_call", [])]
    answer_ok = True
    text = " ".join(m.content for m in transcript if isinstance(m, AIMessage) and m.content)
    if task.get("expected_answer_contains"):
        answer_ok = all(s.lower() in text.lower() for s in task["expected_answer_contains"])
    if task.get("expected_answer"):
        # CRMArena-style tasks are graded on the answer itself, after normalization.
        answer_ok = answer_ok and normalize(task["expected_answer"]) in normalize(text)
    return {"passed": not missing and not forbidden and answer_ok,
            "missing": missing, "forbidden_calls": forbidden, "answer_ok": answer_ok}


def run_task(graph, task: dict, max_turns: int) -> dict:
    reset(task["seed"])
    session_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": session_id}}
    user = SimulatedUser(task["user_goal"])
    text = user.first_message()
    called: list[str] = []
    out = {"messages": []}
    start = time.perf_counter()
    for _ in range(max_turns):
        if STOP in text:
            break
        out = graph.invoke({"messages": [HumanMessage(content=text)], "session_id": session_id}, config)
        for m in out["messages"]:
            if isinstance(m, AIMessage) and m.tool_calls:
                called.extend(tc["name"] for tc in m.tool_calls)
        text = user.reply(out["messages"][-1].content)
    result = grade(task, out["messages"], called)
    result.update(task_id=task["id"], seconds=round(time.perf_counter() - start, 2),
                  tool_calls=called, turns=len(user.history) // 2)
    return result, _to_openai(out["messages"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=Path, default=Path(__file__).parent / "tasks" / "sample_tasks.jsonl")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--only", nargs="*")
    p.add_argument("--out", type=Path, default=Path("runs") / f"eval_{int(time.time())}.jsonl")
    p.add_argument("--schema-variant", choices=["original", "rewritten"],
                   help="tool descriptions to use (overrides TOOL_SCHEMA_VARIANT)")
    args = p.parse_args()

    if args.schema_variant:
        os.environ["TOOL_SCHEMA_VARIANT"] = args.schema_variant
    tracing.init("crm-agent-eval")
    tools = MCPTools()
    graph = build_graph(tools)
    tasks = load_tasks(args.tasks, set(args.only) if args.only else None)
    log_dir = args.out.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (args.out.parent / "tool_specs.json").write_text(json.dumps(tools.specs()))

    per_task: dict[str, list[bool]] = {}
    with args.out.open("w") as f:
        for trial in range(args.trials):
            for task in tasks:
                r, messages = run_task(graph, task, args.max_turns)
                r["trial"] = trial
                (log_dir / f"{task['id']}_{trial}.json").write_text(json.dumps(messages, default=str))
                per_task.setdefault(task["id"], []).append(r["passed"])
                f.write(json.dumps(r, default=str) + "\n")
                print(f"[{trial}] {task['id']:<20} {'PASS' if r['passed'] else 'FAIL'}")

    pass_at_1 = statistics.mean(statistics.mean(v) for v in per_task.values())
    pass_all = statistics.mean(all(v) for v in per_task.values())
    print(f"\npass@1 {pass_at_1:.3f}   pass^{args.trials} {pass_all:.3f}   results -> {args.out}")


if __name__ == "__main__":
    main()
