# 0001 - Project setup and tooling

Date: 2026-11-01
Status: Accepted

## Context

LuxPrediction is a machine learning project that predicts NBA game
outcomes. It is built as a learning project, but with the explicit goal of
reaching production quality: deployed, publicly usable, and maintainable
over time.

Constraints:

- Solo developer, learning ML engineering and MLOps along the way.
- Local development on a MacBook Air M4 (16 GB unified memory), no
  dedicated GPU.
- Small dataset by ML standards (~1,230 NBA games per season).
- The project must stay reproducible on other machines, not just this one.

This ADR records the foundational decisions made before any modeling work
started.

## Decision

**Scope of v1.** Predict the probability that the home team wins a given
game. Point spread, over/under totals, and player-level models are
explicitly out of scope for the first version.

**Language.** Code, documentation, and commit messages in English.

**Python 3.12, managed with uv.** uv handles the virtual environment,
dependency resolution, the Python version itself, and produces a lockfile
(`uv.lock`) pinning exact versions.

**src/ layout.** The package lives in `src/luxprediction/` rather than at
the repository root.

**Tooling.** ruff for linting and formatting, mypy in strict mode for type
checking, pytest for tests, pre-commit to run checks before each commit.

**CI.** GitHub Actions runs lint, type check, and tests on every push and
pull request, on Linux.

**Visibility.** The repository starts private and will be made public once
the project is documented and data-source terms have been reviewed.

## Consequences

**Positive**

- The lockfile makes the environment reproducible across machines.
- The src/ layout prevents imports from working by accident just because
  the shell happens to be in the project directory. If it works installed,
  it works anywhere.
- Strict mypy catches a class of bugs before runtime and forces explicit
  interfaces between modules.
- Running CI on Linux while developing on macOS surfaces
  machine-specific assumptions early.
- pre-commit's `check-added-large-files` guards against accidentally
  committing datasets, a common failure in ML repositories.

**Negative / costs**

- Strict mypy slows down writing exploratory code. Notebooks are excluded
  from type checking for this reason; only `src/` is checked.
- uv is a comparatively new tool with a smaller body of documentation and
  community answers than pip or conda.
- The src/ layout requires the package to be installed (editable mode) for
  imports to resolve, which is an extra failure mode to understand.
- A private repository means no external feedback during early development.

**Operational note**

The project directory must not contain spaces in its path. An earlier setup
under `Documents/ML bball/` broke uv's editable install, because the path is
encoded as a file URL internally. The project now lives at
`~/Documents/luxprediction/`.

## Alternatives considered

**pip + venv, or conda.** Both are more widely documented. uv was chosen for
speed and because it unifies environment, dependency, and Python version
management in one tool with a lockfile by default. conda in particular adds
complexity that this project does not need.

**Flat layout (package at repository root).** Simpler to start, but allows
imports to resolve from the working directory, which hides packaging
problems until deployment.

**Public repository from day one.** Deferred until the data source terms of
use are reviewed and the README states the project's scope and limitations
clearly.
