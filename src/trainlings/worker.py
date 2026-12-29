"""Trains and scores one file. Runs in its own process, because learner code may hang or crash.

    python -m trainlings.worker LEARNER_FILE CHECK_FILE SEED SECONDS

Events go to stdout, one JSON object per line. What the learner prints goes to stderr.
"""

import faulthandler
import json
import os
import sys
import traceback
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

Send = Callable[[dict[str, Any]], None]


def main() -> None:
    file, check, seed, seconds = sys.argv[1:]
    # grade.py stops us much earlier. This is for the case that the tool itself was killed.
    faulthandler.dump_traceback_later(float(seconds), exit=True)
    # Keep the real stdout for events, then point stdout at stderr, so print() cannot mix with events.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")  # type: ignore[union-attr]
    torch.set_num_threads(1)

    def send(event: dict[str, Any]) -> None:
        print(json.dumps(event), file=channel, flush=True)

    work(Path(file), Path(check), int(seed), send)


def work(file: Path, check: Path, seed: int, send: Send) -> None:
    def log(step: int, loss: Any) -> None:
        send({"event": "step", "step": int(step), "loss": float(torch.as_tensor(loss).detach())})

    exercise = types.ModuleType("exercise")
    try:
        torch.manual_seed(seed)
        _run_file(file, exercise)
        result = exercise.train(seed, log)
        checker = types.ModuleType("check")
        _run_file(check, checker)
        with torch.no_grad():  # only the scoring runs without gradients, never the training
            score = float(checker.evaluate(exercise, result, seed))
    except (Exception, SystemExit) as error:
        send({"event": "error", "message": _explain(error, file, exercise)})
    else:
        send({"event": "result", "score": score})


def _run_file(file: Path, module: types.ModuleType) -> None:
    module.__file__ = str(file)
    sys.modules[module.__name__] = module  # dataclasses and pickle look their module up here
    exec(compile(file.read_bytes(), str(file), "exec"), module.__dict__)


def _explain(error: BaseException, file: Path, exercise: types.ModuleType) -> str:
    """What happened and on which line of the learner's file. Never why: that is the puzzle."""
    if isinstance(error, SyntaxError) and error.filename == str(file):
        return f"Line {error.lineno}: Python cannot read this: {error.msg}"
    if isinstance(error, AttributeError) and error.obj is exercise:
        last = len(file.read_bytes().splitlines()) or 1
        return f"Line {last}: your file has no function called {error.name}. The tool needs it."
    what = f"{type(error).__name__}: {error}".removesuffix(": ")
    lines = [
        n for frame, n in traceback.walk_tb(error.__traceback__) if frame.f_code.co_filename == str(file)
    ]
    return f"Line {lines[-1]}: {what}" if lines else f"The tool could not run or score your file: {what}"


if __name__ == "__main__":
    main()
