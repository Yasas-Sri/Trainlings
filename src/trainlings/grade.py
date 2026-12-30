"""Runs one file in a worker process and decides if it passes."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Thread, Timer

from trainlings.catalog import Exercise

TIME_LIMIT = 60  # seconds, for each run


@dataclass(frozen=True)
class Result:
    passed: bool
    seed: int  # the seed of the last run. 1 means that seed 0 passed
    score: float | None  # None if the file did not get as far as a score
    losses: list[float]
    printed: str
    error: str | None
    seconds: float


def passes(exercise: Exercise, score: float) -> bool:
    # A comparison with nan is always False, so nan never passes.
    if exercise.higher_is_better:
        return score >= exercise.pass_mark
    return score <= exercise.pass_mark


def grade(exercise: Exercise, file: Path) -> Result:
    """Seed 0 must pass, and then seed 1 too, because one seed can be lucky. Returns the last run."""
    first = run_once(exercise, file, seed=0)
    if not first.passed:
        return first
    second = run_once(exercise, file, seed=1)
    return replace(second, seconds=first.seconds + second.seconds)


def run_once(exercise: Exercise, file: Path, seed: int = 0, limit: float = TIME_LIMIT) -> Result:
    """Train and score the learner's file with one seed."""
    start = time.monotonic()
    arguments = [str(file), str(exercise.folder / "check.py"), str(seed), str(limit + 5)]
    worker = subprocess.Popen(
        # -u: printed text arrives at once, so it is not lost when we stop the worker.
        # -P: files next to the learner cannot replace real modules.
        [sys.executable, "-u", "-P", "-m", "trainlings.worker", *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,  # its own process group, so we can stop its children too
    )
    # ponytail: keeps the last 10,000 lines, so an endless print() cannot fill the memory
    printed: deque[str] = deque(maxlen=10_000)

    def read_printed() -> None:
        assert worker.stderr
        with worker.stderr as lines:
            printed.extend(lines)

    # Both pipes must be read at the same time. If one is full, the worker waits forever.
    reader = Thread(target=read_printed, daemon=True)
    timer = Timer(limit, _kill, [worker])
    losses: list[float] = []
    score, error = None, None
    try:
        reader.start()
        timer.start()
        assert worker.stdout
        with worker.stdout as events:
            for line in events:
                event = json.loads(line)
                if event["event"] == "step":
                    losses.append(event["loss"])
                    continue
                score, error = event.get("score"), event.get("message")
                break
    finally:  # also after Ctrl+C
        timer.cancel()
        _kill(worker)
        code = worker.wait()
        reader.join(timeout=5)
    seconds = time.monotonic() - start
    if score is None and error is None:
        if seconds >= limit:
            error = (
                f"Your file was still running after {limit:g} seconds, so the tool stopped it. "
                "Look for a loop that never ends, or do fewer steps."
            )
        else:
            error = f"Python stopped suddenly (exit code {code}) before your file was finished."
    return Result(
        passed=score is not None and passes(exercise, score),
        seed=seed,
        score=score,
        losses=losses,
        printed="".join(printed),
        error=error,
        seconds=seconds,
    )


def _kill(worker: subprocess.Popen[str]) -> None:
    """Stop the worker and every process it started. Does nothing if they are gone already."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(worker.pid)], capture_output=True)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS says PermissionError
            os.killpg(worker.pid, signal.SIGKILL)
