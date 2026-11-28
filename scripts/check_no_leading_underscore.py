"""AST-based check: no identifier may start with an underscore (dunders excepted).

Scans src/, tests/ and scripts/ for definitions and bindings whose name starts
with ``_`` and is not a Python-mandated dunder, including the bare ``_``
throwaway. Exits non-zero with a per-violation report. Enforces the project
naming rule from CLAUDE.md.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

SCANNED_DIRS = ("src", "tests", "scripts")
# A dunder is at least __x__: two underscores, one character, two underscores.
MIN_DUNDER_LENGTH = 5


def is_dunder(name: str) -> bool:
    """Return True for Python-mandated dunder names like ``__init__``."""
    return name.startswith("__") and name.endswith("__") and len(name) >= MIN_DUNDER_LENGTH


def is_violation(name: str) -> bool:
    """Return True when a bound name breaks the no-leading-underscore rule."""
    return name.startswith("_") and not is_dunder(name)


def names_bound_by(node: ast.AST) -> Iterator[tuple[str, int]]:
    """Yield (name, lineno) pairs this node binds or defines."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield node.name, node.lineno
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            yield arg.arg, arg.lineno
        for vararg in (args.vararg, args.kwarg):
            if vararg is not None:
                yield vararg.arg, vararg.lineno
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        yield node.id, node.lineno
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        yield node.attr, node.lineno
    if isinstance(node, ast.alias):
        bound = node.asname if node.asname is not None else node.name.split(".")[0]
        yield bound, getattr(node, "lineno", 0)
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        for name in node.names:
            yield name, node.lineno


def check_file(path: Path) -> list[str]:
    """Return a list of violation messages for one Python file."""
    violations: list[str] = []
    if is_violation(path.stem):
        violations.append(f"{path}:1 module name {path.stem!r} starts with an underscore")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        for name, lineno in names_bound_by(node):
            if is_violation(name):
                violations.append(f"{path}:{lineno} identifier {name!r} starts with an underscore")
    return violations


def main() -> int:
    """Scan all configured directories; print violations and return exit code."""
    root = Path(__file__).resolve().parent.parent
    all_violations: list[str] = []
    for directory in SCANNED_DIRS:
        for path in sorted((root / directory).rglob("*.py")):
            all_violations.extend(check_file(path))
    for violation in all_violations:
        print(violation)
    if all_violations:
        print(f"\n{len(all_violations)} naming violation(s) found")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
