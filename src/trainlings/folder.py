"""The learner's folder: one file per exercise."""

import textwrap
from pathlib import Path

from trainlings.catalog import Exercise, load_exercises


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
