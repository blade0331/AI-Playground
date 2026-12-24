# Product Requirements Document

## Overview

AI Playground is a workspace for learning how production AI systems are built, by implementing and comparing working ones. It covers model calls, search and retrieval, RAG, evaluation, tool use, agents, and serving. Each phase leaves behind reusable, tested components and a measured comparison, not only a notebook.

## Problem

Tutorials show how a technique works but usually skip what makes it hold up in use: failure handling, evaluation, cost, latency, and the reasons for choosing one design over another. This project builds each technique far enough to meet those questions and answer them with evidence.

## Target users

| User | Needs |
|---|---|
| **Primary:** the repository owner, a developer who knows these systems at a high level and wants production depth | Failure modes, design alternatives, and tradeoffs backed by runnable checks |
| **Secondary:** developers reading the repository | Small, readable components, runnable examples, and recorded reasons for decisions |

It is not aimed at end users: there is no hosted product or production traffic.

## Goals

1. Build each core technique framework-neutral first, then compare it with more capable approaches.
2. Produce reusable components with typed interfaces, clear errors, and bounded resource use.
3. Back claims with repeatable measurements of quality, latency, and, where relevant, cost.
4. Record why each design was chosen and what would change the decision.

## Non-goals

- A general-purpose framework or a published package.
- State-of-the-art benchmark results.
- Production infrastructure before a phase needs it, such as distributed serving or a managed vector database.

## Scope

| Phase | Outcome |
|---|---|
| 0. Shared foundations | Provider-neutral model calls, embeddings, configuration, caching, and logging |
| 1. Search and retrieval | BM25, dense, and hybrid retrieval compared on the same data |
| 2. RAG | Grounded answers with citations and no-answer handling |
| 3. Evaluation | Golden datasets, answer quality checks, and regression runs |
| 4. Retrieval improvements | Reranking and query rewriting, measured by ablation |
| 5. Model adaptation | Prompting, structured output, and fine-tuning compared |
| 6. Tool-using workflows | Typed tools, state, and human approval |
| 7. Agents | Bounded loops, memory, and routing |
| 8. Serving and operations | A small API or CLI with monitoring and budgets |

Progress is tracked in [TASKS.md](TASKS.md).

## Requirements

- **Runs locally:** tests and examples work without network access or API keys once dependencies, models, and datasets are downloaded. Remote providers are optional.
- **Replaceable parts:** model providers, embedders, and storage sit behind small interfaces.
- **Safe by default:** secrets stay out of source control, prompt text is not logged unless enabled, and model output and retrieved content are treated as untrusted.
- **Bounded:** retries, timeouts, agent loops, and tool permissions have explicit limits.

## Success criteria

- Every completed task has tests that cover its failure paths, plus a small runnable example.
- Every new technique is compared with a simpler baseline on the same evaluation set.
- Tuning data and reporting data are kept separate.
- Significant decisions are recorded with their alternatives.
