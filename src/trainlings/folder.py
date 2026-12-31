"""The learner's folder: one file per exercise, and the progress."""

import json
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from trainlings.catalog import Exercise, load_exercises

PROGRESS = ".trainlings.json"


def starting_text(exercise: Exercise) -> str:
    """The file as the learner first sees it: the story as a comment, then the code."""
    story = textwrap.wrap(exercise.story, width=90)
    lines = [exercise.title, "", *story, "", f"Run it: trainlings run {exercise.name[:2]}"]
    comment = "\n".join(f"# {line}".rstrip() for line in lines)
    return f"{comment}\n\n{(exercise.folder / 'exercise.py').read_text(encoding='utf-8')}"


def make_folder(folder: Path) -> int:
    """Copy the exercises that are not there yet. Returns how many were copied."""
    folder.mkdir(parents=True, exist_ok=True)
    made = 0
    for exercise in load_exercises():
        file = folder / f"{exercise.name}.py"
        if not file.exists():  # never overwrite the learner's work
            file.write_text(starting_text(exercise), encoding="utf-8")
            made += 1
    return made


@dataclass
class Progress:
    done: set[str] = field(default_factory=set)  # names of the solved exercises
    hints: dict[str, int] = field(default_factory=dict)  # how many hints were shown, by name


def load_progress(folder: Path) -> Progress:
    """A damaged file is kept as .bak, and we start again."""
    file = folder / PROGRESS
    if not file.exists():
        return Progress()
    try:
        saved = json.loads(file.read_text(encoding="utf-8"))
        done, hints = saved["done"], saved.get("hints", {})
        if (
            isinstance(done, list)
            and all(isinstance(name, str) for name in done)
            and isinstance(hints, dict)
            and all(isinstance(count, int) and count >= 0 for count in hints.values())
        ):
            return Progress(set(done), hints)
    except (ValueError, KeyError, TypeError):  # not JSON or not text, no "done", not a dict
        pass
    backup = file.with_name(f"{PROGRESS}.bak")
    file.replace(backup)
    print(f"Your progress file was damaged. It is now {backup}, and we start a new one.", file=sys.stderr)
    return Progress()


def save_progress(folder: Path, progress: Progress) -> None:
    # Write a second file, then swap. If the computer stops in the middle, the old file is still good.
    new = folder / f"{PROGRESS}.new"
    text = json.dumps({"done": sorted(progress.done), "hints": progress.hints}, indent=2)
    new.write_text(text, encoding="utf-8")
    new.replace(folder / PROGRESS)
