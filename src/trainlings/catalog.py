"""Loads the exercises that ship inside the package."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

EXERCISES = Path(__file__).parent / "exercises"


@dataclass(frozen=True)
class Variant:
    """A version of the exercise file, made from exact text replacements."""

    kind: str  # "fix", "alt" or "decoy"
    name: str
    edits: tuple[tuple[str, str], ...]  # (find, replace)


@dataclass(frozen=True)
class Exercise:
    name: str  # the folder name, such as "12_the_parrot"
    folder: Path  # holds exercise.py and check.py
    title: str
    story: str
    topic: str
    metric: str
    pass_mark: float
    higher_is_better: bool
    why: str
    hints: tuple[str, ...]
    variants: tuple[Variant, ...]


def load_exercises() -> list[Exercise]:
    """All exercises, in the order the learner meets them."""
    return [_load(file.parent) for file in sorted(EXERCISES.glob("*/exercise.toml"))]


def find_exercises(text: str) -> list[Exercise]:
    """Search by number ("12"), full name ("12_the_parrot") or any part of the name ("parrot")."""
    exercises = load_exercises()
    if text.isdecimal():
        return [e for e in exercises if int(e.name[:2]) == int(text)]
    exact = [e for e in exercises if e.name == text]
    return exact or [e for e in exercises if text and text.lower() in e.name]


def _load(folder: Path) -> Exercise:
    meta = tomllib.loads((folder / "exercise.toml").read_text(encoding="utf-8"))
    return Exercise(
        name=folder.name,
        folder=folder,
        title=meta["title"],
        story=meta["story"],
        topic=meta["topic"],
        metric=meta["metric"],
        pass_mark=meta["pass"],
        higher_is_better=meta.get("higher_is_better", True),
        why=meta["why"],
        hints=tuple(meta["hints"]),
        variants=tuple(
            Variant(v["kind"], v["name"], tuple((find, replace) for find, replace in v["edits"]))
            for v in meta["variant"]
        ),
    )
