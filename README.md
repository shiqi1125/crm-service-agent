# CRM Service Agent

A customer-support agent that works a mock CRM through MCP tools. It verifies identity, looks up orders and cases, answers policy questions from help articles, and makes account changes such as refunds, returns, address updates, and escalations. Every write goes through a deterministic policy layer before it reaches the database.

## Features

- **Multi-agent graph (LangGraph).** A router sends each turn to a planner, a retrieval agent, or an action agent. The planner breaks multi-step requests into ordered steps; the action agent works through them with tool calls; the retrieval agent answers questions from the knowledge base and policies.
- **18 MCP tools over PostgreSQL.** Customers, identity checks, accounts, orders, returns, refunds, cases, comments, escalation, knowledge-base search, and policy lookup. Write tools run in transactions, lock the rows they change, and record every call in an audit log.
- **Policy guardrails.** Rules written in plain Python decide whether a proposed tool call is allowed, blocked, or needs the customer to confirm first: identity before account access, no cross-customer access, refund limits and reasons, order-status checks, allowed escalation queues. The model can propose anything; only calls that pass the rules execute.
- **Confirmation flow.** Before any write, the agent describes exactly what will happen ("refund $12.50 on order o_5001") and waits for a yes or no.
- **Self-reflection on tool errors.** When a tool call fails on its arguments (wrong id format, missing value, unknown record), the agent gets a reflection step: the model sees the call, the error and the tool schema, diagnoses the mistake, and retries with corrected arguments (at most twice per turn). The retry goes through the policy check again. Errors about order state ("only pending orders can be cancelled") are explained to the customer, not retried, and policy blocks are never retried.
- **Rewritten tool schemas.** Clearer tool descriptions spell out units (refunds in cents), id formats, preconditions (verify identity first) and when not to use a tool. Both the original and rewritten descriptions can be selected (`TOOL_SCHEMA_VARIANT`), so their effect can be measured in the harness.
- **Evaluation harness.** A simulated customer with a private goal talks to the agent. When the conversation ends, the harness compares the final database rows with the task's goal state and checks that no forbidden tools were called. Supports repeated trials per task and reports pass@1 and pass^k. Adapters convert tau-bench retail tasks and CRMArena questions into the same format.
- **LoRA fine-tuning.** Passing conversations are converted into tool-calling training examples. Qwen2.5-7B-Instruct is fine-tuned with LoRA (or QLoRA on smaller GPUs) using TRL, then the adapter is merged for serving.
- **vLLM serving.** The merged model is served behind an OpenAI-compatible API with tool-call parsing, request batching, and prefix caching. A Kubernetes deployment manifest is included.
- **Tracing.** Each graph node and tool call is an OpenTelemetry span, exported over OTLP (Jaeger in the compose file).

## Architecture

```
customer ──> LangGraph agent
              ├── route ──> planner ─┐
              │          ├> retrieval ──> respond
              │          └> action <─┘      ▲
              │               │             │
              │        policy.check() ──────┘ (blocked / needs confirmation)
              │               │
              │          MCP client (stdio)
              │               │
              └──────── MCP server ──> PostgreSQL (CRM tables + audit_log)

model calls ──> vLLM (OpenAI-compatible) ──> Qwen2.5-7B + LoRA
```

## Layout

```
crm_agent/       agent graph, routing, policy rules, MCP bridge, prompts, tracing, CLI
mcp_server/      MCP tool server and database helpers
db/schema.sql    CRM schema
eval/            simulated user, task seeds, state-based grader, sample tasks, benchmark adapters
finetune/        trace builder, LoRA/QLoRA training, adapter merge
serve/           vLLM launch script and Kubernetes manifests
tests/           unit tests for policy rules, reflection, tool schemas and benchmark adapters
```

## Getting started

```bash
cp .env.example .env
docker compose up -d postgres jaeger
pip install -e ".[dev]"

crm-agent                    # chat with the agent in the terminal
```

Start the model server (needs a GPU):

```bash
docker compose up -d vllm
# or
bash serve/vllm.sh
```

## Evaluation

```bash
crm-eval --trials 3
crm-eval --only refund-001 adversarial-004
```

Tasks live in `eval/tasks/*.jsonl`. Each task names a database seed, the simulated customer's goal, the expected final rows, and any tools the agent must never call. Question-answering tasks can also carry an expected answer, graded by normalized match against the agent's replies.

Compare tool descriptions on the same tasks:

```bash
crm-eval --trials 3 --schema-variant original
crm-eval --trials 3 --schema-variant rewritten
```

### Public benchmarks

- **tau-bench retail** (`eval/adapters/tau_bench_retail.py`): users and orders from tau-bench's retail data become a database seed, and each task's gold write actions (cancel a pending order, change a pending order's address, return delivered items) become the expected final rows. Grading is by database state, as in tau-bench itself. Tasks that need writes this CRM has no tool for (exchanges, payment or item changes) are skipped and counted.
- **CRMArena** (`eval/adapters/crmarena.py`): knowledge and policy-violation questions are converted to answer-graded tasks, with the org's knowledge articles loaded into the seed so the agent searches the same text.

```bash
python -m eval.adapters.tau_bench_retail --tau-bench ../tau-bench --split test
crm-eval --tasks eval/tasks/tau_retail.jsonl --trials 3

python -m eval.adapters.crmarena --data crmarena.jsonl --knowledge knowledge.jsonl
crm-eval --tasks eval/tasks/crmarena.jsonl
```

## Fine-tuning

```bash
pip install -e ".[finetune]"
python -m finetune.build_traces --runs runs/*.jsonl --logs runs/logs --tools runs/tool_specs.json
python -m finetune.train_lora --qlora
python -m finetune.merge_adapter
```

## Tests

```bash
pytest
```
