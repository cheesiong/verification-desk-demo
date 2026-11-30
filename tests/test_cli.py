"""The commands in the README, run as a reader would run them, in a copy of
the repository so the working tree is never touched."""
import os
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    dst = tmp_path_factory.mktemp("repo") / "demo"
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "out", "__pycache__", ".venv", ".pytest_cache"))
    return dst


def run(repo, *args):
    res = subprocess.run([sys.executable, *args], cwd=repo, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    return res.stdout


def test_evaluate_prints_the_documented_numbers(repo):
    out = run(repo, "evaluate.py", "--quote-test")
    assert out.splitlines() == [
        "Alerted narratives: 2; worth checking per editor: 2",
        "Precision at capacity 3: 100%",
        "  Tampines water notice: first alert 09:20, peak reach 12:00, lead time 160 min",
        "  Meridian Bank withdrawals: first alert 10:00, peak reach 10:30, lead time 30 min",
        "  Not alerted: Flu vaccine batch FL-22 (ended the morning as WATCH: Unsupported claim with high "
        "potential harm but low spread: promote if it accelerates)",
    ]


def test_evaluate_gives_the_same_numbers_without_the_planted_test(repo):
    assert run(repo, "evaluate.py") == run(repo, "evaluate.py", "--quote-test")


def test_run_demo_writes_a_self_contained_console(repo):
    out = run(repo, "run_demo.py", "--quote-test")
    assert "Mode: recorded from a live run of claude-sonnet-5 on Anthropic API, 2026-11-30" in out
    assert "WARNING" not in out
    html = (repo / "out" / "console.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/" not in html and "/*__FONTS__*/" not in html
    assert "noindex" not in html                 # only the public build asks not to be indexed
    assert (repo / "out" / "timeline.json").exists()


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
def test_the_public_page_is_rebuilt_byte_for_byte(repo):
    """docs/index.html (the live page) must be exactly what the code and data
    in this repository produce, so the page and the code can never drift."""
    res = subprocess.run(["sh", "build_page.sh"], cwd=repo, capture_output=True, text=True, timeout=120,
                         env={"PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")})
    assert res.returncode == 0, res.stderr
    assert (repo / "docs" / "index.html").read_bytes() == (ROOT / "docs" / "index.html").read_bytes()
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex, nofollow, noarchive">' in html
