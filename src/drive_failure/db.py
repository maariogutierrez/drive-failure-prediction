"""Open a DuckDB connection with the project settings and the Backblaze S3 secret."""

from __future__ import annotations

from typing import Any

import duckdb

from drive_failure.config import PROJECT_ROOT, load_credentials


def _sql_str(value: str) -> str:
    """Quote a string literal for DuckDB statements that do not take parameters."""
    return "'" + str(value).replace("'", "''") + "'"


def connect(cfg: dict[str, Any], remote: bool = True, database: str = ":memory:",
            memory_limit: str | None = None):
    """Return a DuckDB connection. memory_limit overrides duckdb.memory_limit.

    remote=True loads httpfs + iceberg and creates the S3 secret for the
    Backblaze bucket. Tests use remote=False (no network).
    """
    settings = cfg["duckdb"]
    temp_dir = PROJECT_ROOT / settings["temp_directory"]
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database)
    con.execute(f"SET memory_limit = {_sql_str(memory_limit or settings['memory_limit'])}")
    con.execute(f"SET threads = {int(settings['threads'])}")
    con.execute(f"SET temp_directory = {_sql_str(str(temp_dir))}")
    con.execute(f"SET preserve_insertion_order = {str(bool(settings['preserve_insertion_order']))}")

    if remote:
        for ext in ("httpfs", "iceberg"):
            con.install_extension(ext)
            con.load_extension(ext)
        creds = load_credentials()
        src = cfg["source"]
        con.execute(
            f"""
            CREATE OR REPLACE SECRET drivestats_b2 (
                TYPE s3,
                KEY_ID {_sql_str(creds.key_id)},
                SECRET {_sql_str(creds.application_key)},
                ENDPOINT {_sql_str(src['endpoint'])},
                REGION {_sql_str(src['region'])},
                URL_STYLE 'path',
                SCOPE {_sql_str('s3://' + src['bucket'])}
            )
            """
        )
    return con
