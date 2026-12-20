"""Checks the coding-style rules that ruff cannot check.

The rules come from the project coding-style guide:

- Every function starts with a "# " comment that explains its purpose and ends
  with a full stop.
- No inline conditional expressions ("a if condition else b").
- No statements combined on one line with semicolons (also checked by ruff).
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKED_FOLDERS = ["src", "tests", "scripts", "app", "examples"]
EXCLUDED_FILES = {"original_thesis_code.py"}


def project_python_files() -> list[Path]:
    # Returns the Python files that must follow the coding-style guide.
    files = []

    for folder in CHECKED_FOLDERS:
        for path in sorted((PROJECT_ROOT / folder).rglob("*.py")):
            if path.name not in EXCLUDED_FILES:
                files.append(path)

    return files


def function_purpose_comment(source_lines: list[str], function: ast.AST) -> str | None:
    # Returns the first comment line after a function signature, if there is one.
    body_start = function.body[0].lineno

    for line_number in range(function.lineno, body_start):
        line = source_lines[line_number].strip()

        if line.startswith("#"):
            return line

    return None


@pytest.mark.parametrize("path", project_python_files(), ids=lambda path: path.name)
def test_every_function_has_a_purpose_comment(path):
    # Checks the "# Explanation." comment under every function definition.
    source = path.read_text(encoding="utf-8")
    source_lines = source.splitlines()
    tree = ast.parse(source)
    problems = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            comment = function_purpose_comment(source_lines, node)

            if comment is None:
                problems.append(f"{node.name} (line {node.lineno}) has no purpose comment")
            elif not comment.startswith("# ") or not comment.endswith("."):
                problems.append(f"{node.name} (line {node.lineno}) comment format: {comment}")

    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("path", project_python_files(), ids=lambda path: path.name)
def test_no_inline_conditional_expressions(path):
    # Checks that if/else is never written on one line as an expression.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    line_numbers = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.IfExp)]

    assert not line_numbers, f"Inline if/else found on lines {line_numbers}"


@pytest.mark.parametrize("path", project_python_files(), ids=lambda path: path.name)
def test_no_semicolon_separated_statements(path):
    # Checks that statements are never combined with semicolons.
    source = path.read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    line_numbers = []

    for token in tokens:
        if token.type == tokenize.OP and token.string == ";":
            line_numbers.append(token.start[0])

    assert not line_numbers, f"Semicolons found on lines {line_numbers}"
