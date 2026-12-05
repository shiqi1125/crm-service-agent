"""Turn agent runs into supervised tool-calling examples.

Inputs are eval JSONL files plus the saved message logs for each run. Only passing
trials are kept. Each example is one chat in the Qwen tool-call format, with the tool
schemas in the system prompt so the model learns argument formats alongside behavior.
"""
import argparse
import json
import random
from pathlib import Path


def to_example(messages: list[dict], tool_specs: list[dict]) -> dict:
    system = {
        "role": "system",
        "content": "You are a support agent with access to CRM tools.\n# Tools\n"
        + "\n".join(json.dumps(s["function"]) for s in tool_specs),
    }
    return {"messages": [system] + messages}


def valid_tool_args(msg: dict, tool_specs: dict[str, dict]) -> bool:
    for tc in msg.get("tool_calls", []):
        fn = tc["function"]
        spec = tool_specs.get(fn["name"])
        if spec is None:
            return False
        try:
            args = json.loads(fn["arguments"])
        except json.JSONDecodeError:
            return False
        required = spec["parameters"].get("required", [])
        if any(r not in args for r in required):
            return False
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="eval result JSONL files")
    p.add_argument("--logs", type=Path, required=True, help="directory of per-run message logs")
    p.add_argument("--tools", type=Path, required=True, help="tool specs dumped from MCPTools.specs()")
    p.add_argument("--out", type=Path, default=Path("data/traces"))
    p.add_argument("--val-frac", type=float, default=0.05)
    args = p.parse_args()

    specs = json.loads(args.tools.read_text())
    by_name = {s["function"]["name"]: s["function"] for s in specs}

    examples = []
    for run_file in args.runs:
        for line in run_file.read_text().splitlines():
            r = json.loads(line)
            if not r["passed"]:
                continue
            log = args.logs / f"{r['task_id']}_{r['trial']}.json"
            if not log.exists():
                continue
            messages = json.loads(log.read_text())
            if all(valid_tool_args(m, by_name) for m in messages if m["role"] == "assistant"):
                examples.append(to_example(messages, specs))

    random.Random(0).shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_frac))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("val", examples[:n_val]), ("train", examples[n_val:])):
        with (args.out / f"{name}.jsonl").open("w") as f:
            for ex in rows:
                f.write(json.dumps(ex) + "\n")
    print(f"wrote {len(examples) - n_val} train / {n_val} val examples to {args.out}")


if __name__ == "__main__":
    main()
