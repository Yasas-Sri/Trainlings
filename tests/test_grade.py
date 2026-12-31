"""Starts real workers on tiny fake files. Nothing is really trained."""

import os
import sys
import time
from dataclasses import replace

import pytest

from trainlings.catalog import load_exercises
from trainlings.grade import grade, passes, run_once

CHECK = "def evaluate(exercise, result, seed):\n    return result + seed\n"


@pytest.fixture
def run(tmp_path):
    (tmp_path / "check.py").write_text(CHECK, encoding="utf-8")
    fake = replace(load_exercises()[0], folder=tmp_path, pass_mark=0.9, higher_is_better=True)

    def run(source, how=run_once, **options):
        (tmp_path / "mine.py").write_text(source, encoding="utf-8")
        return how(fake, tmp_path / "mine.py", **options)

    return run


def is_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_good_file(run):
    result = run(
        "def train(seed, log):\n    print('héllo')\n    log(0, 2.0)\n    log(1, 1.0)\n    return 0.95\n"
    )
    assert (result.passed, result.score, result.error) == (True, 0.95, None)
    assert result.losses == [2.0, 1.0]
    assert result.printed == "héllo\n"
    assert 0 < result.seconds < 60


def test_the_seed_reaches_the_worker(run):
    assert run("def train(seed, log): return seed", seed=1).score == 2.0


def test_a_crash_keeps_the_text_and_the_losses(run):
    result = run("def train(seed, log):\n    print('before')\n    log(0, 2.0)\n    return 1 / 0\n")
    assert (result.passed, result.score) == (False, None)
    assert result.error == "Line 4: ZeroDivisionError: division by zero"
    assert result.losses == [2.0]
    assert result.printed == "before\n"


def test_python_itself_dies(run):
    result = run("import os\ndef train(seed, log):\n    os._exit(3)\n")
    assert not result.passed
    assert "stopped suddenly (exit code 3)" in result.error


@pytest.mark.skipif(sys.platform == "win32", reason="looks for processes the POSIX way")
def test_an_endless_loop_is_stopped_and_leaves_no_process_behind(run):
    source = """\
import os, subprocess, sys
def train(seed, log):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    print(os.getpid(), child.pid, end="")
    log(0, 2.0)
    while True:
        pass
"""
    for limit in (5, 30):
        result = run(source, limit=limit)
        if result.losses:
            break  # on a busy computer, 5 seconds can be too short to even start Python
    assert not result.passed
    assert f"still running after {limit} seconds" in result.error
    assert limit <= result.seconds < limit + 5
    assert result.losses == [2.0]
    pids = [int(pid) for pid in result.printed.split()]
    assert len(pids) == 2
    deadline = time.monotonic() + 5
    while any(map(is_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not any(map(is_alive, pids))


@pytest.mark.parametrize(
    ("returns", "passed", "last_seed", "score"),
    [
        ("0.95", True, 1, 1.95),  # good with both seeds
        ("0.95 - 2 * seed", False, 1, -0.05),  # lucky with seed 0
        ("0.5 + 2 * seed", False, 0, 0.5),  # bad with seed 0, so seed 1 never runs
        ("0.95 / (1 - seed)", False, 1, None),  # crashes with seed 1
    ],
)
def test_a_pass_needs_two_seeds(run, returns, passed, last_seed, score):
    result = run(f"def train(seed, log): return {returns}", how=grade)
    assert (result.passed, result.seed) == (passed, last_seed)
    assert result.score == (None if score is None else pytest.approx(score))


def test_seconds_count_both_runs(run):
    source = "import time\ndef train(seed, log):\n    time.sleep(1.5 * (1 - seed))\n    return 0.95\n"
    assert run(source, how=grade).seconds > 1.5


@pytest.mark.parametrize(
    ("score", "higher_is_better", "expected"),
    [
        (0.9, True, True),
        (0.89, True, False),
        (0.9, False, True),
        (0.91, False, False),
        (float("nan"), True, False),
        (float("nan"), False, False),
    ],
)
def test_pass_mark(score, higher_is_better, expected):
    exercise = replace(load_exercises()[0], pass_mark=0.9, higher_is_better=higher_is_better)
    assert passes(exercise, score) is expected
