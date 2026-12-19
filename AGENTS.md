# Project guidance

## Purpose

This repository is a learning workspace for AI systems. The goal is to learn concepts by implementing and comparing working systems, while building reusable components with production-minded interfaces and behavior. Keep the work understandable for a learner: explain important tradeoffs and avoid adding complexity without a clear reason.

## Project layout

- `src/ai_playground/core/`: shared components used across projects, such as model clients, embeddings, configuration, and observability.
- `src/ai_playground/rag/`: retrieval and RAG experiments.
- `src/ai_playground/workflows/`: composed and stateful workflows.
- `src/ai_playground/agentic_ai/`: tool-using and agent experiments.
- `notebooks/`: exploration and prototypes; move reusable logic into the package.
- `models/`: downloaded local model files. Do not commit model weights.

## Implementation conventions

- Prefer small, typed, composable modules with clear inputs, outputs, and errors.
- Keep provider-specific integrations behind replaceable interfaces where practical.
- Make model and workflow choices configurable; avoid embedding machine-specific paths or secrets in code.
- Validate inputs and treat model output and retrieved content as untrusted data.
- Bound retries, timeouts, tool permissions, agent loops, and resource use.
- Include evaluation and observability in AI workflows: quality, latency, and cost should be measurable where relevant.
- Compare approaches against a baseline before adding complexity. Explain meaningful limitations and tradeoffs.
- Use notebooks for investigation, not as the only home for reusable behavior.
- Update `README.md` when the roadmap, setup, or repository structure changes.
- Keep dependencies and `uv.lock` synchronized when changing `pyproject.toml` dependencies.

## Learning approach

Prefer framework-neutral implementations for foundational concepts, then use a framework when evaluating its tradeoffs is part of the learning goal. Favor bounded, inspectable workflows and explicit human review for consequential actions.

## Roadmaps

Use [docs/SHORT_TERM_ROADMAP.md](docs/SHORT_TERM_ROADMAP.md) to track the current implementation checklist and [docs/ROADMAP.md](docs/ROADMAP.md) for the full learning sequence. Keep progress status current as repository work is completed.


## Roadmaps

Use [docs/SHORT_TERM_ROADMAP.md](docs/SHORT_TERM_ROADMAP.md) to track the current implementation checklist and [docs/ROADMAP.md](docs/ROADMAP.md) for the full learning sequence. Keep progress status current as repository work is completed.

