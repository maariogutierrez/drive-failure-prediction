"""`dfp` command-line interface. Python only orchestrates; DuckDB SQL does the work."""

from __future__ import annotations

import typer

from drive_failure.config import load_pipeline_config

app = typer.Typer(help="Drive failure prediction data pipeline (Bronze -> Silver -> Gold).",
                  no_args_is_help=True)


@app.callback()
def main() -> None:
    """Drive failure prediction data pipeline."""


@app.command("check-source")
def check_source() -> None:
    """Step 0: pin the latest Iceberg snapshot and write docs/source_check.md."""
    from drive_failure import check_source as cs

    cfg = load_pipeline_config()
    try:
        cs.run(cfg)
    except Exception as e:  # noqa: BLE001 - show the exact error, never fall back to CSVs
        typer.secho(f"Source check FAILED: {type(e).__name__}: {e}", fg="red", err=True)
        raise typer.Exit(code=1) from e


if __name__ == "__main__":
    app()
