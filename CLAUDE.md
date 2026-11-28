# Project code standards

## Naming — no leading underscores (deliberate project-wide exception to PEP 8)

1. No identifier may start with an underscore: no `_private` functions, methods, attributes,
   variables, module-level constants, classes or module/file names. Express "private" through
   module structure, `__all__`, and docstrings instead.
2. The only allowed exception is Python-mandated dunder names (`__init__`, `__repr__`,
   `__all__`, `__name__`, `__main__`, etc.).
3. No bare `_` as a throwaway variable; use a real name (e.g. `unused_index`).
4. Enforced by `scripts/check_no_leading_underscore.py` via pre-commit and CI.

## Style and tooling

- PEP 8 (except the underscore rule), PEP 257 Google-style docstrings, PEP 484/604 type
  hints on every function and attribute, `from __future__ import annotations` where useful.
- Ruff lint + format: rule sets E, W, F, I, N, UP, B, C4, SIM, RET, PTH, PL, RUF,
  D (google), ANN, S, ERA; line length 100; justify every per-rule ignore in pyproject.toml.
- mypy --strict on src/.

## Design

- SOLID; small single-purpose functions (≤40 lines); no global mutable state; composition
  over inheritance; ABC/Protocol for interfaces; frozen dataclasses for configs/results;
  Enum instead of string flags; custom exception classes instead of bare `except` or
  returning None on failure.
- Descriptive full-word names; single letters only for documented math symbols.
- No magic numbers: config values or UPPER_CASE module constants.
- pathlib, logging (no print in library code), f-strings, context managers.
- Absolute imports, isort grouping, no wildcard imports.
- Tests: pytest, fixtures, parametrize, Arrange-Act-Assert, descriptive names.
