import re

import pytest
from typer.testing import CliRunner

from peerfrontier.cli import app

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run(*args):
    result = runner.invoke(app, [str(a) for a in args])
    text = ANSI.sub("", result.output)
    return result.exit_code, re.sub(r"[ \t]+", " ", text)


def test_generate_writes_files(tmp_path):
    code, out = run("generate", "--seed", 29, "--out", tmp_path / "d")
    assert code == 0
    assert "wrote branches.csv, annual.csv and truth.json" in out
    assert (tmp_path / "d" / "annual.csv").exists()


def test_score_table(data_dir):
    code, out = run("score", "--data", data_dir, "--year", 2025)
    assert code == 0
    assert "Branch efficiency, 2025 (60 branches)" in out
    assert "crs vrs scale_eff rts super_crs super_rank cost_rank" in out
    assert "branches on the CRS frontier" in out
    rows = [line for line in out.splitlines() if re.match(r"^ ?B\d\d ", line)]
    assert len(rows) == 60


def test_score_top_shows_head_and_tail(data_dir):
    code, out = run("score", "--data", data_dir, "--top", 3)
    assert code == 0
    rows = [line for line in out.splitlines() if re.match(r"^ ?B\d\d ", line)]
    assert len(rows) == 6


def test_peers_prints_table_and_sentences(data_dir):
    code, out = run("peers", "--data", data_dir, "--branch", "B54")
    assert code == 0
    assert out.splitlines()[0] == "B54, 2025, CRS score 0.761"
    assert "needs" in out and "of its current inputs" in out
    assert "Staff FTE target" in out
    assert "reduction_pct" in out


def test_peers_errors(data_dir):
    code, _ = run("peers", "--data", data_dir, "--branch", "B99")
    assert code == 2
    code, _ = run("peers", "--data", data_dir, "--branch", "B01", "--rts", "xyz")
    assert code == 2


def test_missing_data_dir_is_a_clean_error(tmp_path):
    code, _ = run("score", "--data", tmp_path / "nowhere")
    assert code == 2
    code, _ = run("score", "--data", tmp_path / "nowhere", "--year", 2031)
    assert code == 2


def test_unknown_year(data_dir):
    code, _ = run("score", "--data", data_dir, "--year", 2031)
    assert code == 2


def test_bootstrap_command(data_dir):
    code, out = run("bootstrap", "--data", data_dir, "--B", 8, "--seed", 5, "--workers", 1)
    assert code == 0
    assert "Bootstrap VRS scores, 2025: B=8, seed=5" in out
    assert "corrected lower upper adjusted" in out


def test_malmquist_command(data_dir):
    code, out = run("malmquist", "--data", data_dir, "--from", 2024, "--to", 2025)
    assert code == 0
    assert "Malmquist productivity change, 2024 to 2025" in out
    assert "median frontier shift (technical change): 1.05" in out
    assert "branches with catch-up below 0.9: 6" in out


def test_report_writes_markdown_and_plot(data_dir, tmp_path):
    out_dir = tmp_path / "out"
    code, out = run(
        "report", "--data", data_dir, "--out", out_dir, "--B", 6, "--seed", 5, "--workers", 1
    )
    assert code == 0, out
    md = (out_dir / "report.md").read_text()
    assert "# Branch efficiency report, 2025" in md
    assert "## Peers for the 10 least efficient branches" in md
    assert md.count("### B") == 10
    assert "## Bootstrap intervals (VRS, B = 6, 95%)" in md
    assert "## Malmquist, 2024 to 2025" in md
    png = (out_dir / "frontier.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000


@pytest.mark.parametrize("cmd", ["score", "peers", "bootstrap", "malmquist", "report", "generate"])
def test_help_lists_each_command(cmd):
    code, out = run(cmd, "--help")
    assert code == 0 and "Usage" in out
