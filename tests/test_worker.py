"""The files here are tiny fakes, so nothing is really trained."""

import json
import math
import subprocess
import sys

import pytest

from trainlings.worker import work

CHECK = "def evaluate(exercise, result, seed):\n    return exercise.predict(result) + seed\n"
GOOD = """\
import torch

def train(seed, log):
    print("hello from the learner")
    w = torch.ones(1, requires_grad=True)
    loss = (w * 3).sum()
    loss.backward()
    log(0, loss)
    log(1, 0.5)
    return w

def predict(w):
    assert not torch.is_grad_enabled()
    return w.grad.item()
"""


@pytest.fixture
def run(tmp_path):
    def run(source, check=CHECK):
        (tmp_path / "mine.py").write_text(source, encoding="utf-8")
        (tmp_path / "check.py").write_text(check, encoding="utf-8")
        events = []
        work(tmp_path / "mine.py", tmp_path / "check.py", 0, events.append)
        return events

    return run


def test_events_and_printed_text_use_different_channels(tmp_path):
    (tmp_path / "mine.py").write_text(GOOD, encoding="utf-8")
    (tmp_path / "check.py").write_text(CHECK, encoding="utf-8")
    arguments = [tmp_path / "mine.py", tmp_path / "check.py", "1", "60"]
    command = [sys.executable, "-m", "trainlings.worker", *arguments]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert [json.loads(line) for line in done.stdout.splitlines()] == [
        {"event": "step", "step": 0, "loss": 3.0},
        {"event": "step", "step": 1, "loss": 0.5},
        {"event": "result", "score": 4.0},
    ]
    assert done.stderr == "hello from the learner\n"
    assert done.returncode == 0


def test_the_worker_ends_by_itself_when_nobody_stops_it(tmp_path):
    (tmp_path / "mine.py").write_text("while True: pass", encoding="utf-8")
    command = [sys.executable, "-m", "trainlings.worker", tmp_path / "mine.py", "unused", "0", "1"]
    assert subprocess.run(command, capture_output=True, timeout=60).returncode != 0


def test_log_is_optional(run):
    assert run("def train(seed, log): return 2\ndef predict(x): return x") == [
        {"event": "result", "score": 2.0}
    ]


def test_nan_is_a_score_not_a_crash(run):
    (event,) = run("def train(seed, log): return float('nan')\ndef predict(x): return x")
    assert event["event"] == "result"
    assert math.isnan(event["score"])


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("x = 1\ndef train(seed, log:\n    pass\n", "Line 2: Python cannot read this: "),
        ("x = 1\ny = 2\n", "Line 2: your file has no function called train. The tool needs it."),
        (
            "def train(seed, log):\n    return 1\n",
            "Line 2: your file has no function called predict. The tool needs it.",
        ),
        ("def train(seed, log):\n    x = 1\n    return x / 0\n", "Line 3: ZeroDivisionError: "),
        ("def train(seed, log):\n    return 1\ndef predict(x):\n    return [][x]\n", "Line 4: IndexError: "),
        (
            "import torch\ndef train(seed, log):\n    torch.ones(2) @ torch.ones(3)\n",
            "Line 3: RuntimeError: ",
        ),
        ("import torch\ndef train(seed, log):\n    torch.nope\n", "Line 3: AttributeError: "),
        ("def train(seed, log):\n    exit()\n", "Line 2: SystemExit"),
        (
            "def train(seed):\n    return 1\n",
            "The tool could not run or score your file: TypeError: train() ",
        ),
    ],
)
def test_errors_say_what_happened_and_where(run, source, message):
    event = run(source)[-1]
    assert event["event"] == "error"
    assert event["message"].startswith(message)
