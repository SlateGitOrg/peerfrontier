"""Markdown report and frontier plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from peerfrontier.bootstrap import BootstrapResult  # noqa: E402
from peerfrontier.malmquist import MalmquistResult  # noqa: E402
from peerfrontier.scoring import PeerReport  # noqa: E402


def md_table(df: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    """Render a frame as a GitHub-flavoured markdown table (index becomes the first column)."""
    formats = formats or {}
    cols = [df.index.name or "id", *df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for c in df.columns:
            v = row[c]
            cells.append(format(v, formats[c]) if c in formats and not _is_str(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _is_str(v) -> bool:
    return isinstance(v, str)


def bootstrap_frame(ids, res: BootstrapResult) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "vrs": res.theta,
            "bias": res.bias,
            "corrected": res.corrected,
            "lower": res.lower,
            "upper": res.upper,
            "adjusted": np.where(res.applied, "yes", "no"),
        },
        index=pd.Index(ids, name="branch"),
    )
    return df


def malmquist_frame(ids, res: MalmquistResult) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "catch_up": res.efficiency_change,
            "frontier_shift": res.technical_change,
            "malmquist": res.index,
        },
        index=pd.Index(ids, name="branch"),
    )


def malmquist_summary(m: pd.DataFrame) -> list[str]:
    return [
        f"branches: {len(m)}",
        f"median catch-up (efficiency change): {m['catch_up'].median():.3f}",
        f"median frontier shift (technical change): {m['frontier_shift'].median():.3f}",
        f"median Malmquist index: {m['malmquist'].median():.3f}",
        f"branches with catch-up below 0.9: {int((m['catch_up'] < 0.9).sum())}",
        f"branches with a Malmquist index above 1: {int((m['malmquist'] > 1).sum())}",
    ]


def frontier_plot(frame: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """Teller transactions against consumer loans per staff FTE, CRS-efficient branches marked."""
    x = frame["teller_txn_k"] / frame["fte"]
    y = frame["consumer_loans_m"] / frame["fte"]
    on = (table["crs"] >= 1.0 - 1e-6).reindex(frame.index)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=110)
    ax.scatter(x[~on], y[~on], s=28, color="#8a9bb0", label="inside the frontier")
    ax.scatter(
        x[on],
        y[on],
        s=60,
        color="#c0392b",
        edgecolor="black",
        linewidth=0.6,
        label="on the frontier (CRS score 1)",
    )
    for b in frame.index[on]:
        ax.annotate(b, (x[b], y[b]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("teller transactions (k) per staff FTE")
    ax.set_ylabel("consumer loans ($M) per staff FTE")
    ax.set_title("Output mix per staff FTE, frontier branches marked")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def build_report(
    year: int,
    table: pd.DataFrame,
    weakest: list[PeerReport],
    boot: pd.DataFrame,
    boot_meta: BootstrapResult,
    malm: pd.DataFrame,
    years: tuple[int, int],
) -> str:
    parts = [f"# Branch efficiency report, {year}", ""]
    parts += [
        "## Scores",
        "",
        md_table(
            table[
                ["crs", "vrs", "scale_eff", "rts", "super_crs", "super_rank", "cost_rank"]
            ].sort_values(["super_rank"]),
            {"crs": ".3f", "vrs": ".3f", "scale_eff": ".3f", "super_crs": ".3f"},
        ),
        "",
    ]
    parts += ["## Peers for the 10 least efficient branches", ""]
    for rep in weakest:
        parts += [f"### {rep.branch} (CRS score {rep.theta:.3f})", ""]
        parts += [" ".join(rep.sentences), ""]
        parts += [md_table(rep.peers, {"lambda": ".3f", "fte": ".2f", "opex_k": ".1f"}), ""]
    parts += [
        f"## Bootstrap intervals (VRS, B = {boot_meta.reps}, {boot_meta.level:.0%})",
        "",
        f"Silverman bandwidth {boot_meta.bandwidth:.4f}. Bias correction was applied to "
        f"{int(boot_meta.applied.sum())} of {len(boot)} branches.",
        "",
        md_table(
            boot, {"vrs": ".3f", "bias": ".3f", "corrected": ".3f", "lower": ".3f", "upper": ".3f"}
        ),
        "",
        f"## Malmquist, {years[0]} to {years[1]}",
        "",
        *[f"- {line}" for line in malmquist_summary(malm)],
        "",
        md_table(malm.sort_values("malmquist"), {c: ".3f" for c in malm.columns}),
        "",
        "![frontier](frontier.png)",
        "",
    ]
    return "\n".join(parts)
