"""Really trains, about a minute in total. Run it with: uv run pytest -m slow"""

import pytest
from typer.testing import CliRunner

from trainlings.catalog import load_exercises
from trainlings.cli import app

pytestmark = pytest.mark.slow
ONE_PER_TOPIC = {e.topic: e for e in reversed(load_exercises())}.values()  # the first of each topic


@pytest.mark.parametrize("exercise", ONE_PER_TOPIC, ids=lambda e: e.name)
def test_the_shipped_file_fails_and_the_main_fix_passes(exercise, tmp_path):
    source = (exercise.folder / "exercise.py").read_text(encoding="utf-8")
    file = tmp_path / "mine.py"
    arguments = ["run", exercise.name, "--file", str(file)]

    file.write_text(source, encoding="utf-8")
    done = CliRunner().invoke(app, arguments)
    assert done.exit_code == 1
    assert "Not yet" in done.output  # it fails because of the score, not because of a crash

    (fix,) = [v for v in exercise.variants if v.kind == "fix"]
    for find, replacement in fix.edits:
        source = source.replace(find, replacement)
    file.write_text(source, encoding="utf-8")
    assert CliRunner().invoke(app, arguments).exit_code == 0
