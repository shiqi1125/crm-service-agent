# CRM Service Agent

A customer-support agent that works a mock CRM through MCP tools. It verifies identity, looks up orders and cases, answers policy questions from help articles, and makes account changes such as refunds, returns, address updates, and escalations. Every write goes through a deterministic policy layer before it reaches the database.

## Features

- **Multi-agent graph (LangGraph).** A router sends each turn to a planner, a retrieval agent, or an action agent. The planner breaks multi-step requests into ordered steps; the action agent works through them with tool calls; the retrieval agent answers questions from the knowledge base and policies.
- **18 MCP tools over PostgreSQL.** Customers, identity checks, accounts, orders, returns, refunds, cases, comments, escalation, knowledge-base search, and policy lookup. Write tools run in transactions, lock the rows they change, and record every call in an audit log.
- **Policy guardrails.** Rules written in plain Python decide whether a proposed tool call is allowed, blocked, or needs the customer to confirm first: identity before account access, no cross-customer access, refund limits and reasons, order-status checks, allowed escalation queues. The model can propose anything; only calls that pass the rules execute.
- **Confirmation flow.** Before any write, the agent describes exactly what will happen ("refund $12.50 on order o_5001") and waits for a yes or no.
- **Evaluation harness.** A simulated customer with a private goal talks to the agent. When the conversation ends, the harness compares the final database rows with the task's goal state and checks that no forbidden tools were called. Supports repeated trials per task and reports pass@1 and pass^k.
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
eval/            simulated user, task seeds, state-based grader, sample tasks
finetune/        trace builder, LoRA/QLoRA training, adapter merge
serve/           vLLM launch script and Kubernetes manifests
tests/           unit tests for the policy layer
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

Tasks live in `eval/tasks/*.jsonl`. Each task names a database seed, the simulated customer's goal, the expected final rows, and any tools the agent must never call.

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
