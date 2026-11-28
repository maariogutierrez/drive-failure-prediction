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


# ============================================================ explainability
# One colour per feature family (validated slots + neutral grey for the 9th).
FAMILY_COLORS = {"smart_197": "#257de0", "smart_5": "#f47230", "smart_187": "#00b894",
                 "any_critical": "#f2a600", "smart_188": "#ee7fac", "smart_198": "#008a17",
                 "drive_model": "#6a4ce2", "age": "#ec4647", "capacity": "#999999"}
FAMILY_SHORT = {"smart_5": "Reallocated (5)", "smart_187": "Uncorrectable (187)",
                "smart_188": "Cmd timeouts (188)", "smart_197": "Pending (197)",
                "smart_198": "Offline uncorr. (198)", "any_critical": "Any critical warning",
                "age": "Age", "drive_model": "Drive model & maker", "capacity": "Capacity"}


def fig_explain_importance(g: dict, st: dict, out: Path) -> Path:
    """Three views of global family importance (D30) with D31 intervals."""
    style()
    fams = sorted(g["permutation"], key=lambda f: g["ranks"]["permutation_cost"][f])
    y = np.arange(len(fams))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    colors = [FAMILY_COLORS[f] for f in fams]

    a = np.array([g["view_a"]["alert_rows"][f] for f in fams])
    allr = np.array([st["families"][f]["mean_abs_contribution"] for f in fams])
    lo = allr - np.array([st["families"][f]["mean_abs_ci"][0] for f in fams])
    hi = np.array([st["families"][f]["mean_abs_ci"][1] for f in fams]) - allr
    axes[0].barh(y, a, height=0.6, color=colors, edgecolor="white", linewidth=2,
                 label="on the 795 val alerts")
    axes[0].errorbar(allr, y, xerr=[lo, hi], fmt="D", color=TEXT, ms=5, elinewidth=1.2,
                     capsize=3, label="all val rows (95% bootstrap CI, D31)")
    axes[0].set_title("(a) mean |contribution|, log-odds", loc="left")
    axes[0].legend(loc="lower right", fontsize=8)

    dc = np.array([g["permutation"][f]["delta_cost_mean"] for f in fams]) / 1000
    dmin = dc - np.array([min(g["permutation"][f]["delta_cost"]) for f in fams]) / 1000
    dmax = np.array([max(g["permutation"][f]["delta_cost"]) for f in fams]) / 1000 - dc
    axes[1].barh(y, dc, height=0.6, color=colors, edgecolor="white", linewidth=2)
    axes[1].errorbar(dc, y, xerr=[dmin, dmax], fmt="none", ecolor=TEXT, elinewidth=1.2,
                     capsize=3)
    axes[1].set_title("(b) Δ val cost if shuffled, US$ k", loc="left")

    dp = np.array([g["permutation"][f]["delta_pr_auc_mean"] for f in fams])
    axes[2].barh(y, dp, height=0.6, color=colors, edgecolor="white", linewidth=2)
    axes[2].set_title("(c) Δ PR-AUC if shuffled", loc="left")
    axes[0].set_yticks(y, [FAMILY_SHORT[f] for f in fams])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("range over 3 seeded shuffles")
    fig.suptitle("Global drivers of the selected model (families sorted by cost impact)",
                 x=0.01, y=0.99, ha="left", va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, out)


def fig_effect_curves(g: dict, t_star: float, logit_ref: float, out: Path) -> Path:
    """Effect of each SMART family and of age with all else at the healthy reference."""
    style()
    fams = ["smart_5", "smart_187", "smart_188", "smart_197", "smart_198", "age"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True)
    for ax, fam in zip(axes.ravel(), fams, strict=True):
        c = g["effect_curves"][fam]
        x = np.asarray(c["x"], dtype=float)
        col = FAMILY_COLORS[fam]
        ax.plot(x, c["steady"]["logit"], "-", color=col, label="steady (at level for 30+ d)")
        if "jump" in c:
            ax.plot(x, c["jump"]["logit"], "--", color=col, label="jump (rose from 0 today)")
        rug = np.asarray(c["rug"], dtype=float)
        ax.plot(rug, np.full(len(rug), -5.6), "|", color=MUTED, ms=8, alpha=0.4)
        ax.axhline(t_star, color=TEXT, lw=1.2, ls=":")
        ax.axhline(logit_ref, color=MUTED, lw=1.0)
        if fam != "age":
            ax.set_xscale("symlog", linthresh=1)
            top = max(float(x.max()), 10.0)
            decades = int(np.ceil(np.log10(top)))
            step = max(1, int(np.ceil(decades / 4)))
            ax.set_xticks([0] + [10.0 ** d for d in range(0, decades + 1, step)])
            ax.set_xlim(-0.3, top * 1.5)
            ax.set_xlabel("raw count (log scale, 0 included)")
        else:
            ax.set_xlabel("age (years)")
        drop = max(c[k]["largest_drop"] for k in ("steady", "jump") if k in c)
        ok = all(c[k]["monotone"] for k in ("steady", "jump") if k in c)
        tag = "" if fam == "age" else ("  ✓ monotone" if ok else f"  ✗ drop {drop:.2f}")
        ax.set_title(f"{FAMILY_SHORT[fam]}{tag}", loc="left", fontsize=10)
        ax.set_ylim(-6, max(t_star + 0.8, 2))
    axes[0, 0].set_ylabel("logit (all else = healthy reference)")
    axes[1, 0].set_ylabel("logit (all else = healthy reference)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 1].legend(handles, labels, loc="upper left", fontsize=8)
    axes[0, 0].text(0.02, t_star, " alert line t*", va="bottom", fontsize=8, color=TEXT,
                    transform=axes[0, 0].get_yaxis_transform())
    axes[0, 0].text(0.02, logit_ref, " healthy reference", va="bottom", fontsize=8,
                    color=MUTED, transform=axes[0, 0].get_yaxis_transform())
    fig.suptitle("Effect curves: one family varied, everything else at a typical healthy "
                 "drive (ticks: values at val alerts)", x=0.01, y=0.99, ha="left", va="top",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, out)


def fig_manufacturer_profile(g: dict, out: Path) -> Path:
    """Mean family contributions by manufacturer (val), with the missing-flag part."""
    style()
    prof = {m: v for m, v in g["manufacturer_profile_val"].items() if m != "Other"}
    makers = sorted(prof, key=lambda m: -prof[m]["rows"])
    fams = list(FAMILY_COLORS)
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    y = np.arange(len(makers))
    pos, neg = np.zeros(len(makers)), np.zeros(len(makers))
    for f in fams:
        vals = np.array([prof[m]["mean_contribution"][f] for m in makers])
        left = np.where(vals >= 0, pos, neg)
        ax.barh(y, vals, left=left, height=0.55, color=FAMILY_COLORS[f], edgecolor="white",
                linewidth=1.5, label=FAMILY_SHORT[f])
        pos += np.where(vals >= 0, vals, 0)
        neg += np.where(vals < 0, vals, 0)
    miss = np.array([prof[m]["mean_missing_flags"] for m in makers])
    ax.plot(miss, y, "o", ms=9, color="white", markeredgecolor=TEXT, markeredgewidth=2,
            label="of which: missing-value flags", zorder=5)
    ax.axvline(0, color=TEXT, lw=1)
    labels = [f"{m}\nrecall {prof[m]['val_recall'] * 100:.0f}% (val)" for m in makers]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean contribution vs the healthy reference (log-odds), val rows")
    ax.set_title("Where each maker's risk comes from", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    return save(fig, out)


def fig_agreement(ag: dict, out: Path) -> Path:
    """Slopegraphs of family ranks: LR vs LightGBM (A), on alerts and on all rows."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, (k_lr, k_gb, rho, title) in zip(axes, [
            ("rank_lr_alerts", "rank_lgbm_alerts", ag["spearman_alert_rows"], "val alerts"),
            ("rank_lr", "rank_lgbm", ag["spearman_all_rows"], "all val rows (sample)")],
            strict=True):
        for f, r1 in ag[k_lr].items():
            r2 = ag[k_gb][f]
            ax.plot([0, 1], [r1, r2], "-o", color=FAMILY_COLORS[f], ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, lw=2)
            ax.text(-0.04, r1, FAMILY_SHORT[f], ha="right", va="center", fontsize=8)
            ax.text(1.04, r2, FAMILY_SHORT[f], ha="left", va="center", fontsize=8)
        ax.set_xticks([0, 1], ["Logistic regression\n(selected)", "LightGBM (A)\nTreeSHAP"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(f"{title}: Spearman ρ = {rho:.2f}", loc="left")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
    axes[0].invert_yaxis()
    fig.suptitle("Family importance ranks (1 = most important)", x=0.01, y=0.99, ha="left",
                 va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save(fig, out)


def fig_waterfalls(cases: dict, logit_ref: float, t_star: float, out: Path) -> Path:
    """Reference logit -> family contributions -> final logit, vs the alert line t*."""
    style()
    order = ["tp", "early", "fp", "fn"]
    titles = {"tp": "True positive", "early": "Early alert", "fp": "False positive",
              "fn": "Missed failure (FN)"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, key in zip(axes.ravel(), order, strict=True):
        c = cases[key]["contributions"]
        fams = sorted(c, key=lambda f: -abs(c[f]))
        x0 = logit_ref
        rows = [("healthy reference", 0, x0, MUTED)]
        for f in fams:
            rows.append((FAMILY_SHORT[f], x0, x0 + c[f], FAMILY_COLORS[f]))
            x0 += c[f]
        rows.append(("this drive", 0, x0, TEXT))
        y = np.arange(len(rows))
        for i, (_, a, b, col) in enumerate(rows):
            if i in (0, len(rows) - 1):
                ax.barh(i, b - (-8), left=-8, height=0.6, color=col, alpha=0.35)
                ax.plot([b], [i], "o", color=col, ms=6)
            else:
                ax.barh(i, b - a, left=a, height=0.6, color=col, edgecolor="white",
                        linewidth=1.5)
                if abs(b - a) >= 0.05:
                    ax.text(max(a, b) + 0.12, i, f"{b - a:+.1f}".replace("-", "−"),
                            va="center", fontsize=7, color=TEXT)
        ax.axvline(t_star, color=TEXT, lw=1.2, ls=":")
        ax.text(t_star, -0.9, " t*", fontsize=8, color=TEXT)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(-8, max(t_star, x0) + 1.5)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{titles[key]} · drive {cases[key]['serial']}", loc="left", fontsize=10)
        ax.set_xlabel("logit (log-odds)")
    fig.suptitle("Worked cases from 2025: how each family moves the logit", x=0.01, y=0.99,
                 ha="left", va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save(fig, out)


def fig_stability(st: dict, out: Path) -> Path:
    """Rank intervals per family over the bootstrap refits (D31)."""
    style()
    fams = sorted(st["families"], key=lambda f: st["families"][f]["rank"])
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for i, f in enumerate(fams):
        e = st["families"][f]
        col = FAMILY_COLORS[f]
        ax.plot(e["rank_ci"], [i, i], "-", color=col, lw=6, alpha=0.5,
                solid_capstyle="round")
        ax.plot([e["rank"]], [i], "o", color=col, ms=9, markeredgecolor="white",
                markeredgewidth=2)
        if e["unstable"]:
            flip = e.get("sign_flip_share")
            note = f"unstable (sign flips {flip:.0%})" if flip else "unstable"
            ax.text(9.6, i, note, va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(fams)), [FAMILY_SHORT[f] for f in fams])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("rank by mean |contribution| (bar: 95% interval over 30 refits)")
    ax.set_title("Stability of the family ranking (all val rows)", loc="left")
    ax.grid(axis="y", visible=False)
    return save(fig, out)
