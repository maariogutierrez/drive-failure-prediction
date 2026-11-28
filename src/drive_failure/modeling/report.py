"""Report tables and figures for docs/model_selection.md and docs/test_evaluation.md.

Tables are written between `<!-- BEGIN auto:<name> -->` / `<!-- END auto:<name> -->`
markers, so re-running `dfp model report` refreshes the numbers and keeps the prose.
Every number comes from models/*.json, which name the lineage runs they come from.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drive_failure.config import PROJECT_ROOT  # noqa: E402

# Fixed categorical slots (validated: colour-blind-safe adjacent pairs; contrast
# relief = legends + direct labels + the tables in the docs). Colour follows the entity.
COLORS = {"logreg_b": "#257de0", "rf_b": "#f47230", "lgbm_b": "#00b894",
          "lgbm_a": "#f2a600", "smart_rule": "#ee7fac", "run_to_failure": "#666666"}
STYLES = {"logreg_b": "-", "rf_b": "--", "lgbm_b": "-", "lgbm_a": "-.", "smart_rule": ":",
          "run_to_failure": "-"}
LABELS = {"logreg_b": "Logistic regression (B)", "rf_b": "Random forest (B)",
          "lgbm_b": "LightGBM (B)", "lgbm_a": "LightGBM (A)", "smart_rule": "SMART rule",
          "run_to_failure": "Run to failure"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(path)
    return path


def money(x: float | None, digits: int = 0) -> str:
    if x is None:
        return "-"
    return f"−${-x:,.{digits}f}" if x < 0 else f"${x:,.{digits}f}"


def money_ci(ci) -> str:
    return f"[{money(ci[0])}, {money(ci[1])}]"


def pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "-"
    return f"{x * 100:.{digits}f}%".replace("-", "−")


def pct_ci(ci) -> str:
    return f"[{pct(ci[0])}, {pct(ci[1])}]"


def table(header: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_sections(path: Path, sections: dict[str, str], template: str) -> None:
    """Fill auto sections; create the file from `template` if it does not exist."""
    text = path.read_text() if path.exists() else template
    for name, body in sections.items():
        pat = re.compile(rf"(<!-- BEGIN auto:{name} -->\n).*?(<!-- END auto:{name} -->)", re.S)
        if not pat.search(text):
            text += f"\n<!-- BEGIN auto:{name} -->\n<!-- END auto:{name} -->\n"
        text = pat.sub(lambda m, b=body: m.group(1) + b.rstrip() + "\n" + m.group(2), text)
    path.write_text(text)


def lineage_files(command: str) -> list[str]:
    """runs/*.json of successful runs of a `dfp model ...` command."""
    out = []
    for f in sorted((PROJECT_ROOT / "runs").glob("*.json")):
        try:
            j = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if j.get("command") == command and j.get("status") == "success":
            out.append(f"runs/{f.name}")
    return out


def lineage_for_run(run_id: str) -> str | None:
    """The `dfp model train` lineage file that trained a run id."""
    for f in sorted((PROJECT_ROOT / "runs").glob("*.json"), reverse=True):
        j = json.loads(f.read_text())
        trained = j.get("modeling", {}).get("trained", [])
        if j.get("command") == "model train" and any(t["run_id"] == run_id for t in trained):
            return f"runs/{f.name}"
    return None


# ================================================================== figures
def fig_cost_vs_tau(comp: dict[str, Any], models_dir: Path, bayes_tau: float,
                    out: Path) -> Path:
    style()
    rows = {r["candidate"]: r for r in comp["rows"]}
    base = rows["run_to_failure"]["cost"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    lo, xmin = [], []
    for cand in ("logreg_b", "rf_b", "lgbm_b", "lgbm_a"):
        r = rows[cand]
        t = pd.read_parquet(models_dir / r["run_id"] / "val_tau_table.parquet")
        t = t[(t["tau"] > 0) & (t["tau"] <= 1)]
        xmin.append(t.loc[t["cost"] <= base * 1.25, "tau"].min())
        ax.plot(t["tau"], t["cost"] / 1e6, STYLES[cand], color=COLORS[cand],
                label=LABELS[cand])
        ax.plot([r["tau"]], [r["cost"] / 1e6], "o", ms=8, color=COLORS[cand],
                markeredgecolor="white", markeredgewidth=2, zorder=5)
        lo.append(t["cost"].min())
    ax.axhline(base / 1e6, color=COLORS["run_to_failure"], lw=1.5,
               label=f"Run to failure ({money(base)})")
    ax.axvline(bayes_tau, color=MUTED, lw=1.2, ls="--")
    ax.text(bayes_tau, 0.02, f"  Bayes τ* = {bayes_tau:.3f}",
            transform=ax.get_xaxis_transform(), va="bottom", ha="left", color=MUTED,
            fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(min(xmin) * 0.8, 1.05)
    ax.set_ylim(min(lo) / 1e6 * 0.9, base / 1e6 * 1.25)
    ax.set_xlabel("Alert threshold τ (calibrated probability, log scale)")
    ax.set_ylabel("Val replay cost (US$ million)")
    ax.set_title("Validation cost vs threshold (dots: val-tuned τ)", loc="left")
    ax.legend(loc="upper right", ncol=1)
    return save(fig, out)


def fig_pr_curves(comp: dict[str, Any], metas: dict[str, dict], out: Path) -> Path:
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for cand in ("logreg_b", "rf_b", "lgbm_b", "lgbm_a"):
        m = metas[cand]
        pr = pd.DataFrame(m["pr_curve"])
        pr = pr[pr["recall"] > 0]
        ax.plot(pr["recall"], pr["precision"], STYLES[cand], color=COLORS[cand],
                label=f"{LABELS[cand]} (PR-AUC {m['val_row_metrics']['pr_auc']:.3f})")
    rule = pd.DataFrame(metas["smart_rule"]["pr_curve"])
    pt = rule[(rule["recall"] > 0) & (rule["recall"] < 1)].iloc[0]
    ax.plot([pt["recall"]], [pt["precision"]], "D", ms=8, color=COLORS["smart_rule"],
            markeredgecolor="white", markeredgewidth=2,
            label=f"SMART rule (PR-AUC {metas['smart_rule']['val_row_metrics']['pr_auc']:.3f})")
    base = metas["logreg_b"]["val_positive_rows"] / metas["logreg_b"]["val_labelled_rows"]
    ax.axhline(base, color=MUTED, lw=1.2, ls="--")
    ax.text(0.01, base * 1.15, f"base rate {base:.2%}", ha="left", va="bottom",
            color=MUTED, fontsize=9, transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Recall (positive rows)")
    ax.set_ylabel("Precision (log scale)")
    ax.set_title("Precision-recall on val rows (row level)", loc="left")
    ax.legend(loc="upper right")
    return save(fig, out)


def fig_reliability(metas: dict[str, dict], out: Path) -> Path:
    style()
    cands = ("logreg_b", "rf_b", "lgbm_b", "lgbm_a")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, cand in zip(axes, cands, strict=True):
        m = metas[cand]
        for key, ls, lab in (("before", "--", "prior-corrected"), ("after", "-", "final")):
            rel = pd.DataFrame(m["reliability"][key])
            rel = rel[(rel["mean_pred"] > 0) & (rel["observed"] > 0)]
            ax.plot(rel["mean_pred"], rel["observed"], ls, marker="o", ms=4,
                    color=COLORS[cand] if key == "after" else MUTED, lw=1.6, label=lab)
        lim = [1e-5, 1]
        ax.plot(lim, lim, color=GRID, lw=1.2, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        cal = m["calibration"]
        note = ("final = prior-corrected" if cal["method"] == "prior"
                else "final = prior + isotonic")
        ax.set_title(f"{LABELS[cand]}\n{note}", loc="left", fontsize=10)
        ax.set_xlabel("Mean predicted p")
    axes[0].set_ylabel("Observed positive rate")
    axes[0].legend(loc="upper left")
    fig.suptitle("Reliability on val (log-spaced bins; diagonal = perfect calibration)",
                 x=0.01, y=0.99, ha="left", va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, out)


def fig_test_cost(rows: list[dict], out: Path) -> Path:
    style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.set_axisbelow(True)
    names = [r["candidate"] for r in rows]
    cost = np.array([r["cost"] for r in rows]) / 1e6
    lo = cost - np.array([r["cost_ci"][0] for r in rows]) / 1e6
    hi = np.array([r["cost_ci"][1] for r in rows]) / 1e6 - cost
    y = np.arange(len(rows))
    ax.barh(y, cost, height=0.55, color=[COLORS[n] for n in names], edgecolor="white",
            linewidth=2)
    ax.errorbar(cost, y, xerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=4)
    for yi, c, h in zip(y, cost, hi, strict=True):
        ax.text(c + h + cost.max() * 0.02, yi, f"${c:,.2f}M", va="center", color=TEXT,
                fontsize=9)
    ax.set_yticks(y, [LABELS[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, (cost + hi).max() * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test replay cost 2025 (US$ million), 95% bootstrap CI by drive")
    ax.set_title("Test cost: model vs baselines", loc="left")
    return save(fig, out)


def fig_test_recall_quarter(quarters: dict[str, dict[str, Any]], out: Path) -> Path:
    """quarters: candidate -> {"Q1": {"recall": ..}, ...}"""
    style()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    qs = ["Q1", "Q2", "Q3", "Q4"]
    for cand, per_q in quarters.items():
        vals = [np.nan if per_q[q]["recall"] is None else per_q[q]["recall"] * 100
                for q in qs]
        ax.plot(qs, vals, STYLES[cand], marker="o", ms=8, color=COLORS[cand],
                markeredgecolor="white", markeredgewidth=2, label=LABELS[cand])
        ax.text(3.08, vals[-1], LABELS[cand], va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.2, 3.9)
    ax.set_ylabel("Recall (% of failures caught in time)")
    ax.set_xlabel("Quarter of 2025 (by failure date)")
    ax.set_title("Test recall per quarter", loc="left")
    ax.legend(loc="upper left")
    return save(fig, out)
