"""`dfp` command-line interface. Python only orchestrates; DuckDB SQL does the work."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Any

import typer

from drive_failure.config import load_pipeline_config

app = typer.Typer(help="Drive failure prediction data pipeline (Bronze -> Silver -> Gold).",
                  no_args_is_help=True)

StartOpt = Annotated[str | None, typer.Option(help="First date to read (YYYY-MM-DD).")]
EndOpt = Annotated[str | None, typer.Option(help="Last date to read (YYYY-MM-DD).")]
DevOpt = Annotated[bool, typer.Option("--dev", help="Dev range from pipeline.yaml "
                                      "(read 2023-12-01 -> 2024-02-29, Gold for 2024-01).")]
ForceOpt = Annotated[bool, typer.Option("--force", help="Rebuild months already built.")]


model_app = typer.Typer(help="WP3 modelling: sample, train, compare, select, test, report.",
                        no_args_is_help=True)
app.add_typer(model_app, name="model")


@app.callback()
def main() -> None:
    """Drive failure prediction data pipeline."""


@model_app.callback()
def model_main() -> None:
    """WP3 modelling (config/modeling.yaml). Test data is touched only by `dfp model test`."""


def _ranges(cfg: dict[str, Any], start: str | None, end: str | None, dev: bool):
    from drive_failure.pipeline import d

    if dev:
        if start or end:
            raise typer.BadParameter("--dev cannot be combined with --start/--end")
        dv = cfg["dev"]
        return d(dv["start"]), d(dv["end"]), d(dv["gold_start"]), d(dv["gold_end"])
    s = d(start or cfg["range"]["start"])
    e = d(end or cfg["range"]["end"])
    if s > e:
        raise typer.BadParameter(f"--start {s} is after --end {e}")
    gs = max(s, d(cfg["gold_range"]["start"]))
    ge = min(e, d(cfg["gold_range"]["end"]))
    return s, e, gs, ge


def _run(command: str, start: str | None, end: str | None, dev: bool, force: bool,
         steps: tuple[str, ...]) -> None:
    from drive_failure.lineage import Lineage, current_cost_table
    from drive_failure.pipeline import Pipeline, paths

    cfg = load_pipeline_config()
    s, e, gs, ge = _ranges(cfg, start, end, dev)
    lin = Lineage(command + (" --dev" if dev else ""), paths(cfg)["runs"])
    cost = current_cost_table(paths(cfg)["costs"], dt.date.today())
    lin.data["cost_table"] = cost
    pipe = None
    try:
        pipe = Pipeline(cfg, lin, s, e, gs, ge, force=force)
        typer.echo(f"{command}: read {s} -> {e}; Gold {gs} -> {ge}; "
                   f"snapshot {pipe.pin['snapshot_id']}")
        if "silver" in steps:
            pipe.run_silver()
        if "gold" in steps:
            if gs > ge:
                typer.echo("No Gold months in this range.")
            else:
                pipe.run_gold()
        if "summary" in steps and gs <= ge:
            _print_table(pipe.run_summary(cost))
    except Exception as exc:
        qr = pipe.qr.as_list() if pipe else []
        path = lin.write("failed", qr, f"{type(exc).__name__}: {exc}")
        typer.secho(f"{command} FAILED: {type(exc).__name__}: {exc}", fg="red", err=True)
        typer.echo(f"lineage: {path}")
        raise typer.Exit(code=1) from exc
    path = lin.write("success", pipe.qr.as_list())
    warn = pipe.qr.failures(critical_only=False)
    n = len(pipe.qr.results)
    typer.echo(f"quality: {n - len(warn)}/{n} checks passed, {len(warn)} warning(s)")
    for w in warn:
        typer.secho(f"  WARNING [{w.layer}] {w.name}: {w.detail}", fg="yellow")
    typer.echo(f"lineage: {path}")


def _print_table(rows: list[tuple]) -> None:
    def fmt(v: Any) -> str:
        return f"{v:,}" if isinstance(v, int) else str(v)
    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(cells[0]))]
    for i, r in enumerate(cells):
        typer.echo("  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)))
        if i == 0:
            typer.echo("  ".join("-" * w for w in widths))


def _model_run(command: str, body) -> None:
    """Run a `dfp model ...` body with lineage; failures exit non-zero."""
    from drive_failure.config import load_modeling_config
    from drive_failure.modeling.tracking import start_lineage

    cfg, mcfg = load_pipeline_config(), load_modeling_config()
    lin = start_lineage(f"model {command}", cfg, mcfg)
    try:
        body(cfg, mcfg, lin)
    except Exception as exc:
        path = lin.write("failed", error=f"{type(exc).__name__}: {exc}")
        typer.secho(f"model {command} FAILED: {type(exc).__name__}: {exc}", fg="red", err=True)
        typer.echo(f"lineage: {path}")
        raise typer.Exit(code=1) from exc
    path = lin.write("success")
    typer.echo(f"peak memory: {lin.data['peak_rss_mb']:,.0f} MB")
    typer.echo(f"lineage: {path}")


@model_app.command("sample")
def model_sample() -> None:
    """Training sample (D11), train-window encoder stats, window facts and the
    never-alert consistency check on val and test (no model, no test labels used)."""
    from drive_failure.modeling import evaluate

    _model_run("sample", evaluate.run_sample)


@model_app.command("train")
def model_train(
    candidate: Annotated[list[str] | None, typer.Option(
        "--candidate", help="Candidate id from config/modeling.yaml (repeatable).")] = None,
    all_: Annotated[bool, typer.Option("--all", help="Train every candidate.")] = False,
    force: ForceOpt = False,
) -> None:
    """Fit candidates on the training sample, score val, calibrate, tune tau (val only)."""
    from drive_failure.config import load_modeling_config
    from drive_failure.modeling import evaluate

    known = list(load_modeling_config()["candidates"])
    chosen = known if all_ else (candidate or [])
    if not chosen or any(c not in known for c in chosen):
        raise typer.BadParameter(f"use --all or --candidate with one of {known}")
    _model_run("train", lambda cfg, mcfg, lin: evaluate.run_train(cfg, mcfg, lin, chosen,
                                                                     force))


@model_app.command("compare")
def model_compare() -> None:
    """Val comparison: best grid point per candidate, paired bootstrap CIs by drive."""
    from drive_failure.modeling import evaluate

    _model_run("compare", evaluate.run_compare)


@model_app.command("select")
def model_select(force: ForceOpt = False) -> None:
    """Apply D16 and freeze models/selection.json (refused after test unless --force)."""
    from drive_failure.modeling import evaluate

    _model_run("select", lambda cfg, mcfg, lin: evaluate.run_select(cfg, mcfg, lin, force))


@model_app.command("test")
def model_test(
    force: Annotated[bool, typer.Option("--force", help="Allow a second look at test "
                                        "(logged as a warning in lineage and the report).")]
    = False,
    appendix: Annotated[bool, typer.Option("--appendix", help="Also score the other "
                                           "candidates (appendix, not used for selection).")]
    = False,
) -> None:
    """Task 4: evaluate the frozen selection ONCE on test (D17)."""
    from drive_failure.modeling import evaluate

    _model_run("test", lambda cfg, mcfg, lin: evaluate.run_test(cfg, mcfg, lin, force,
                                                                   appendix))


@model_app.command("explain")
def model_explain(
    part: Annotated[str, typer.Option(help="global | local | stability | all")] = "all",
    force: ForceOpt = False,
) -> None:
    """Explain the frozen selected model (D27-D34). Each part caches its results."""
    from drive_failure.modeling import explain_parts

    if part not in ("global", "local", "stability", "all"):
        raise typer.BadParameter("--part must be global, local, stability or all")
    _model_run("explain", lambda cfg, mcfg, lin: explain_parts.run_explain(cfg, mcfg, lin,
                                                                          part, force))


@model_app.command("report")
def model_report() -> None:
    """Figures + docs/model_selection.md (and docs/test_evaluation.md after test)."""
    from drive_failure.modeling import evaluate

    _model_run("report", evaluate.run_report)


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


@app.command()
def silver(start: StartOpt = None, end: EndOpt = None, dev: DevOpt = False,
           force: ForceOpt = False) -> None:
    """Bronze (remote) -> Silver, month by month, plus the whole-range Silver tables."""
    _run("silver", start, end, dev, force, ("silver",))


@app.command()
def gold(start: StartOpt = None, end: EndOpt = None, dev: DevOpt = False,
         force: ForceOpt = False) -> None:
    """Silver -> Gold (features, labels, split), month by month."""
    _run("gold", start, end, dev, force, ("gold",))


@app.command()
def build(start: StartOpt = None, end: EndOpt = None, dev: DevOpt = False,
          force: ForceOpt = False) -> None:
    """Silver + Gold + summary. Resumable: built months are skipped unless --force."""
    _run("build", start, end, dev, force, ("silver", "gold", "summary"))


@app.command()
def summary(start: StartOpt = None, end: EndOpt = None, dev: DevOpt = False) -> None:
    """Write data/gold/summary/ (per-split counts, KPI baseline) and print it."""
    _run("summary", start, end, dev, False, ("summary",))


if __name__ == "__main__":
    app()
