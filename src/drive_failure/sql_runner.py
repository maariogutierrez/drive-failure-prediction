"""Render and run the plain DuckDB SQL files in sql/.

SQL files use `{{ name }}` placeholders. Values are SQL fragments built by the
helpers below (date literals, relation names, numbers) from trusted config,
never from user data. A missing parameter is an error, so a typo cannot
silently produce wrong SQL.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

from drive_failure.config import PROJECT_ROOT

SQL_DIR = PROJECT_ROOT / "sql"
_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def date_lit(value: dt.date | str) -> str:
    return f"DATE '{dt.date.fromisoformat(str(value)).isoformat()}'"


def str_lit(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def render(sql: str, params: dict[str, Any]) -> str:
    missing = sorted({m for m in _PLACEHOLDER.findall(sql) if m not in params})
    if missing:
        raise KeyError(f"SQL parameters not provided: {missing}")
    out = []
    for line in sql.splitlines(keepends=True):
        if line.lstrip().startswith("--"):
            # never inject values into comments (a multi-line value would escape the comment)
            out.append(_PLACEHOLDER.sub(lambda m: f"<{m.group(1)}>", line))
        else:
            out.append(_PLACEHOLDER.sub(lambda m: str(params[m.group(1)]), line))
    return "".join(out)


def load(relpath: str) -> str:
    return (SQL_DIR / relpath).read_text()


def split_statements(sql: str) -> list[str]:
    """Split on ';' at line ends. Our SQL files never put ';' inside strings."""
    parts = re.split(r";\s*(?:\n|$)", sql)
    out = []
    for part in parts:
        body = "\n".join(line for line in part.splitlines() if not line.strip().startswith("--"))
        if body.strip():
            out.append(part.strip())
    return out


def run_file(con, relpath: str, params: dict[str, Any] | None = None) -> None:
    sql = render(load(relpath), params or {})
    for stmt in split_statements(sql):
        con.execute(stmt)


def sql_path(path: Path) -> str:
    """A filesystem path as a SQL string literal."""
    return str_lit(str(path))


def query(con, relpath: str, params: dict[str, Any] | None = None):
    """Run a single-SELECT SQL file and return the DuckDB result."""
    stmts = split_statements(render(load(relpath), params or {}))
    if len(stmts) != 1:
        raise ValueError(f"{relpath}: expected exactly one statement, got {len(stmts)}")
    return con.execute(stmts[0])


def relation(con, relpath: str, params: dict[str, Any] | None = None):
    """A single-SELECT SQL file as a lazy DuckDB relation (streams with to_arrow_reader)."""
    stmts = split_statements(render(load(relpath), params or {}))
    if len(stmts) != 1:
        raise ValueError(f"{relpath}: expected exactly one statement, got {len(stmts)}")
    return con.sql(stmts[0])
