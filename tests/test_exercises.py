"""Fast checks on the exercise files. Nothing is trained here; scripts/audit.py does that."""

import re
import tomllib
from pathlib import Path

import pytest
import torch

from trainlings import data

EXERCISES = Path(data.__file__).parent / "exercises"
FOLDERS = sorted(p.parent for p in EXERCISES.glob("*/exercise.toml"))
SPOILERS = re.compile(r"\b(bug|broken|fix|fixme|todo|wrong|mistake|hint)\b", re.IGNORECASE)


def meta(folder: Path) -> dict:
    return tomllib.loads((folder / "exercise.toml").read_text())


def test_numbers_have_no_gaps():
    assert [int(f.name[:2]) for f in FOLDERS] == list(range(1, len(FOLDERS) + 1))


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda f: f.name)
def test_metadata_is_complete(folder):
    m = meta(folder)
    assert {"title", "story", "topic", "metric", "pass", "why", "hints", "variant"} <= m.keys()
    assert len(m["hints"]) == 3
    kinds = [v["kind"] for v in m["variant"]]
    assert kinds.count("fix") == 1, "exactly one main solution"
    assert kinds.count("decoy") >= 2, "at least two wrong fixes that people really try"
    assert set(kinds) <= {"fix", "alt", "decoy"}


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda f: f.name)
def test_every_edit_matches_exactly_once(folder):
    for v in meta(folder)["variant"]:
        source = (folder / "exercise.py").read_text()
        for find, replace in v["edits"]:
            assert source.count(find) == 1, f"{v['name']}: {find!r}"
            source = source.replace(find, replace)
        compile(source, v["name"], "exec")


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda f: f.name)
def test_learner_file_does_not_give_the_answer_away(folder):
    assert not SPOILERS.search((folder / "exercise.py").read_text())


def test_data_is_repeatable():
    makers = [
        "spirals",
        "house_prices",
        "many_classes",
        "sensors",
        "arrows",
        "who_came_first",
        "repeats",
        "habits",
    ]
    for name in makers:
        first, second = getattr(data, name)(50, 3), getattr(data, name)(50, 3)
        pairs = zip(first, second, strict=True) if isinstance(first, tuple) else [(first, second)]
        assert all(torch.equal(a, b) for a, b in pairs), name
