# 0002 - Keep the repository out of iCloud-synced folders

Date: 2026-12-17
Status: Accepted

## Context

The test suite stopped resolving the package locally: `import luxprediction`
raised `ModuleNotFoundError` while CI stayed green on every commit.

The cause is a three-way interaction:

1. The src/ layout (ADR 0001) requires the package to be installed for
   imports to resolve. uv installs it editable, via a `.pth` file in
   `site-packages` pointing at `src/`.
2. CPython's `site.addpackage()` skips any `.pth` file carrying the macOS
   `UF_HIDDEN` flag. The guard was added for security and is present in
   3.12.12 and later; it fails silently, with no warning.
3. iCloud Drive sets `UF_HIDDEN` on that `.pth` file. The repository lives
   in `~/Documents`, which macOS syncs to iCloud by default.

This was isolated with a single variable. Using the same uv 0.13.17, the same
Python 3.12 and the same build backend, a throwaway project outside
`~/Documents` got an unflagged `.pth` and imported cleanly three times out of
three, while this repository's `.pth` came back flagged `hidden` and failed
to import five times out of five.

CI never saw it because Linux has no `UF_HIDDEN`, so the problem was
invisible to every check that was supposed to catch it.

Upgrading uv from 0.11.3 to 0.13.17 did not help, which rules out uv as the
source of the flag. `chflags nohidden` clears it, but the flag returns on the
next install, so it is not a fix.

## Decision

The repository should live outside any iCloud-synced folder, for example
`~/code/luxprediction`. Until it moves:

- `pyproject.toml` adds `src` to pytest's `pythonpath`, so the test suite
  resolves the package without relying on the `.pth` file.
- Scripts and notebooks need `PYTHONPATH=src`, or `uv run --no-editable`.

## Consequences

**Positive**

- The test suite runs locally again, and the workaround is scoped to pytest
  rather than hidden in a shell profile.
- The failure is recorded, so the next silent `ModuleNotFoundError` on a
  macOS machine is a lookup rather than an investigation.

**Negative / costs**

- Adding `src` to pytest's `pythonpath` weakens ADR 0001's guarantee that
  imports only resolve when the package is genuinely installed. Packaging
  problems can now hide from the test suite, though CI still installs the
  package and would still catch them.
- The split between a working test suite and scripts that need
  `PYTHONPATH=src` is an inconsistency a newcomer will trip over.

## Alternatives considered

**Move the repository now.** The real fix, and still recommended, but it
changes paths outside this repository and is the developer's call.

**`uv run --no-editable`.** Avoids the `.pth` file entirely, but reinstalls
the package on change, which is slower and easy to forget.

**Clear the flag in a pre-commit hook or Makefile.** Rejected: it treats a
recurring symptom and leaves the suite broken for anyone who skips the hook.
