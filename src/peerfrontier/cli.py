"""Command line interface."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import typer

from peerfrontier import data as dataio
from peerfrontier.bootstrap import bootstrap_vrs
from peerfrontier.generate import write_network
from peerfrontier.malmquist import malmquist
from peerfrontier.report import (
    bootstrap_frame,
    build_report,
    frontier_plot,
    malmquist_frame,
    malmquist_summary,
)
from peerfrontier.scoring import least_efficient, peer_report, score_table

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Branch efficiency benchmarking by data envelopment analysis.",
)

DataOpt = typer.Option(Path("data"), "--data", help="Directory with branches.csv and annual.csv.")
YearOpt = typer.Option(2025, "--year", help="Year to analyse.")
WorkersOpt = typer.Option(0, "--workers", help="Bootstrap processes; 0 picks up to 8 by CPU count.")


def text_table(df: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    """Fixed-width text table with right-aligned numbers."""
    formats = formats or {}
    cols = [df.index.name or "id", *df.columns]
    rows = []
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for c in df.columns:
            v = row[c]
            if c in formats and not isinstance(v, str):
                cells.append(format(v, formats[c]))
            else:
                cells.append(str(v))
        rows.append(cells)
    widths = [
        max(len(cols[i]), *(len(r[i]) for r in rows)) if rows else len(cols[i])
        for i in range(len(cols))
    ]
    fmt = "  ".join(f"{{:>{w}}}" for w in widths)
    lines = [fmt.format(*cols), "  ".join("-" * w for w in widths)]
    lines += [fmt.format(*r) for r in rows]
    return "\n".join(lines)


def _load_year(data: Path, year: int) -> pd.DataFrame:
    try:
        _, annual = dataio.load(data)
        return dataio.year_frame(annual, year)
    except dataio.DataError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc


def _workers(n: int) -> int:
    return n if n > 0 else max(1, min(8, os.cpu_count() or 1))


@app.command()
def generate(
    seed: int = typer.Option(29, "--seed", help="Seed for the synthetic network."),
    out: Path = typer.Option(Path("data"), "--out", help="Output directory."),
) -> None:
    """Write a seeded synthetic network: branches.csv, annual.csv and truth.json."""
    write_network(out, seed)
    typer.echo(f"wrote branches.csv, annual.csv and truth.json to {out}")


@app.command()
def score(data: Path = DataOpt, year: int = YearOpt, top: int = typer.Option(0, "--top")) -> None:
    """CRS, VRS and scale efficiency, super-efficiency rank and cost-per-transaction rank."""
    frame = _load_year(data, year)
    table = score_table(frame).sort_values(["super_rank"])
    shown = table[["crs", "vrs", "scale_eff", "rts", "super_crs", "super_rank", "cost_rank"]]
    if top > 0:
        shown = pd.concat([shown.head(top), shown.tail(top)])
    typer.echo(f"Branch efficiency, {year} ({len(table)} branches)")
    typer.echo(
        text_table(shown, {"crs": ".3f", "vrs": ".3f", "scale_eff": ".3f", "super_crs": ".3f"})
    )
    infeasible = int((table["vrs_super_basis"] != "vrs").sum())
    typer.echo(
        f"\n{int((table['crs'] >= 1 - 1e-6).sum())} branches on the CRS frontier; "
        f"VRS super-efficiency is infeasible for {infeasible} (CRS fallback)."
    )


@app.command()
def peers(
    branch: str = typer.Option(..., "--branch", help="Branch id, e.g. B17."),
    data: Path = DataOpt,
    year: int = YearOpt,
    rts: str = typer.Option("crs", "--rts", help="crs or vrs."),
) -> None:
    """Peer branches with weights, input targets and output shortfalls."""
    if rts not in ("crs", "vrs"):
        typer.echo("error: --rts must be crs or vrs", err=True)
        raise typer.Exit(2)
    frame = _load_year(data, year)
    try:
        rep = peer_report(frame, branch, rts)
    except KeyError:
        typer.echo(f"error: unknown branch {branch!r}", err=True)
        raise typer.Exit(2) from None
    typer.echo(f"{branch}, {year}, {rts.upper()} score {rep.theta:.3f}\n")
    if not rep.peers.empty:
        typer.echo(text_table(rep.peers, {"lambda": ".3f", "fte": ".2f", "opex_k": ".1f"}))
        typer.echo("")
    typer.echo(text_table(rep.inputs, {"actual": ".2f", "target": ".2f", "reduction_pct": ".1f"}))
    typer.echo("")
    typer.echo(text_table(rep.shortfalls, {"actual": ".1f", "target": ".1f", "gain": ".1f"}))
    typer.echo("")
    for line in rep.sentences:
        typer.echo(line)


@app.command()
def bootstrap(
    data: Path = DataOpt,
    year: int = YearOpt,
    reps: int = typer.Option(2000, "--B", help="Bootstrap replications."),
    seed: int = typer.Option(5, "--seed"),
    workers: int = WorkersOpt,
    top: int = typer.Option(0, "--top", help="Show only the top and bottom N rows."),
) -> None:
    """Simar-Wilson smoothed bootstrap: bias-corrected VRS scores with 95% intervals."""
    frame = _load_year(data, year)
    X, Y = dataio.matrices(frame)
    res = bootstrap_vrs(X, Y, reps=reps, seed=seed, workers=_workers(workers))
    table = bootstrap_frame(frame.index, res).sort_values(["corrected", "vrs"], ascending=False)
    shown = pd.concat([table.head(top), table.tail(top)]) if top > 0 else table
    typer.echo(
        f"Bootstrap VRS scores, {year}: B={reps}, seed={seed}, bandwidth {res.bandwidth:.4f}, "
        f"bias correction applied to {int(res.applied.sum())} of {len(table)} branches"
    )
    typer.echo(
        text_table(
            shown, {"vrs": ".3f", "bias": ".3f", "corrected": ".3f", "lower": ".3f", "upper": ".3f"}
        )
    )


@app.command("malmquist")
def malmquist_cmd(
    data: Path = DataOpt,
    from_year: int = typer.Option(2024, "--from"),
    to_year: int = typer.Option(2025, "--to"),
    top: int = typer.Option(0, "--top", help="Show only the N lowest and highest indices."),
) -> None:
    """Malmquist productivity change split into catch-up and frontier shift."""
    f0 = _load_year(data, from_year)
    f1 = _load_year(data, to_year)
    if list(f0.index) != list(f1.index):
        typer.echo("error: the two years need the same branches", err=True)
        raise typer.Exit(2)
    X0, Y0 = dataio.matrices(f0)
    X1, Y1 = dataio.matrices(f1)
    table = malmquist_frame(f0.index, malmquist(X0, Y0, X1, Y1))
    typer.echo(f"Malmquist productivity change, {from_year} to {to_year}")
    for line in malmquist_summary(table):
        typer.echo(f"  {line}")
    typer.echo("")
    table = table.sort_values(["malmquist"])
    shown = pd.concat([table.head(top), table.tail(top)]) if top > 0 else table
    typer.echo(text_table(shown, {c: ".3f" for c in table.columns}))


@app.command()
def report(
    data: Path = DataOpt,
    out: Path = typer.Option(Path("out"), "--out"),
    year: int = YearOpt,
    reps: int = typer.Option(500, "--B", help="Bootstrap replications for the report."),
    seed: int = typer.Option(5, "--seed"),
    workers: int = WorkersOpt,
) -> None:
    """Write report.md and frontier.png."""
    frame = _load_year(data, year)
    prior = _load_year(data, year - 1)
    X, Y = dataio.matrices(frame)
    table = score_table(frame)
    weakest = [peer_report(frame, b) for b in least_efficient(table, 10)]
    boot_res = bootstrap_vrs(X, Y, reps=reps, seed=seed, workers=_workers(workers))
    boot = bootstrap_frame(frame.index, boot_res).sort_values(["vrs", "corrected"])
    X0, Y0 = dataio.matrices(prior)
    malm = malmquist_frame(frame.index, malmquist(X0, Y0, X, Y))
    out.mkdir(parents=True, exist_ok=True)
    text = build_report(year, table, weakest, boot, boot_res, malm, (year - 1, year))
    (out / "report.md").write_text(text)
    frontier_plot(frame, table, out / "frontier.png")
    typer.echo(f"wrote report.md and frontier.png to {out}")
