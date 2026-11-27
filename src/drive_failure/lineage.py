"""Run lineage: every CLI run writes runs/<timestamp>.json (WP2 governance)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

from drive_failure.config import PROJECT_ROOT


def git_commit() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=False).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def current_cost_table(cost_dir: Path, today: dt.date | None = None) -> dict[str, Any]:
    """Latest cost table by upload date in its file name (cost_table_YYYY-MM-DD.csv).
    All versions are kept; the run records which one it used."""
    today = today or dt.date.today()
    versions = []
    for p in sorted(cost_dir.glob("cost_table_*.csv")):
        try:
            d = dt.date.fromisoformat(p.stem.removeprefix("cost_table_"))
        except ValueError:
            continue
        if d <= today:
            versions.append((d, p))
    if not versions:
        raise FileNotFoundError(f"No cost_table_YYYY-MM-DD.csv in {cost_dir}")
    d, p = max(versions)
    header, values = p.read_text().strip().splitlines()[:2]
    row = dict(zip(header.split(","), values.split(","), strict=True))
    return {"file": str(p.relative_to(PROJECT_ROOT)), "version_date": d.isoformat(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "drive_price_usd": float(row["drive_price_usd"]),
            "unplanned_failure_cost_usd": float(row["unplanned_failure_cost_usd"]),
            "source": row.get("source")}


def peak_rss_mb() -> float:
    """Peak resident memory of this process (Linux reports KB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def gold_manifest_commits(gold_daily_root: Path) -> dict[str, str | None]:
    """Commit that built each Gold month, from the partition manifests."""
    out = {}
    for f in sorted(gold_daily_root.glob("year=*/month=*/_manifest.json")):
        key = f"{f.parent.parent.name[5:]}-{f.parent.name[6:]}"
        out[key] = json.loads(f.read_text()).get("git_commit")
    return out


class Lineage:
    def __init__(self, command: str, runs_dir: Path):
        self.t0 = time.perf_counter()
        self.started = dt.datetime.now(dt.UTC).replace(microsecond=0)
        self.runs_dir = runs_dir
        self.data: dict[str, Any] = {
            "command": command,
            "started_at": self.started.isoformat(),
            "git": git_commit(),
            "source": None,
            "date_range": None,
            "cost_table": None,
            "row_counts": {"bronze": {}, "silver": {}, "gold": {}},
            "duplicates_removed": {},
            "flagged_rows": {},
            "timings_s": {},
            "warnings": [],
            "quality_checks": [],
            "status": "running",
        }

    def timing(self, key: str, seconds: float) -> None:
        self.data["timings_s"][key] = round(seconds, 2)

    def write(self, status: str, quality: list[dict] | None = None,
              error: str | None = None) -> Path:
        self.data["status"] = status
        if quality is not None:
            self.data["quality_checks"] = quality
        if error:
            self.data["error"] = error
        self.data["wall_time_s"] = round(time.perf_counter() - self.t0, 1)
        self.data["peak_rss_mb"] = peak_rss_mb()
        self.data["finished_at"] = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{self.started.strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_text(json.dumps(self.data, indent=2, default=str))
        return path


class ModelLineage(Lineage):
    """Lineage of a `dfp model ...` run: the pipeline fields that apply, plus a
    `modeling` section (D18). Written to the same runs/<timestamp>.json format."""

    def __init__(self, command: str, runs_dir: Path, source: dict[str, Any],
                 gold_commits: dict[str, str | None], cost_table: dict[str, Any],
                 modeling_config: dict[str, Any]):
        super().__init__(command, runs_dir)
        for key in ("row_counts", "duplicates_removed", "flagged_rows"):
            self.data.pop(key)
        self.data["source"] = source
        self.data["gold_manifest_commits"] = gold_commits
        self.data["cost_table"] = cost_table
        self.data["modeling_config"] = modeling_config
        self.data["modeling"] = {}
