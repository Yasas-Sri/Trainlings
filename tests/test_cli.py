import pytest
from typer.testing import CliRunner

from trainlings import cli
from trainlings.catalog import find_exercises
from trainlings.grade import Result


def run(*args):
    return CliRunner().invoke(cli.app, ["run", *map(str, args)])


@pytest.fixture
def fake_grade(monkeypatch, tmp_path):
    """Skips the training and returns the given result. Gives back the --file arguments."""
    file = tmp_path / "mine.py"
    file.touch()

    def fake(**changes):
        values = {
            "passed": False,
            "seed": 0,
            "score": 0.5,
            "losses": [2.0, 0.25],
            "printed": "",
            "error": None,
        }
        result = Result(**(values | {"seconds": 1.0} | changes))
        monkeypatch.setattr(cli, "grade", lambda exercise, file: result)
        return "--file", file

    return fake


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("12", ["12_the_parrot"]),
        ("1", ["01_wont_settle"]),
        ("12_the_parrot", ["12_the_parrot"]),
        ("Parrot", ["12_the_parrot"]),
        ("the_", ["03_stuck_at_the_start", "12_the_parrot"]),
        ("99", []),
        ("", []),
    ],
)
def test_find_by_number_name_or_part(text, names):
    assert [e.name for e in find_exercises(text)] == names


def test_pass(fake_grade):
    done = run("parrot", *fake_grade(passed=True, seed=1, score=0.95))
    assert done.exit_code == 0
    assert "Passed" in done.output


def test_fail_shows_the_loss_next_to_the_real_score(fake_grade):
    done = run("parrot", *fake_grade())
    assert done.exit_code == 1
    assert "The parrot" in done.output
    for line in ("training loss   2 -> 0.25", "real score      0.5 ", "to pass         at least 0.9"):
        assert line in done.output
    assert "Not yet" in done.output


def test_fail_with_the_second_seed_only(fake_grade):
    assert "not with seed 1" in run("parrot", *fake_grade(seed=1)).output


def test_low_scores_can_be_the_goal(fake_grade):
    assert "at most 0.05" in run("17", *fake_grade()).output


def test_a_real_crash_shows_the_line_and_the_printed_text(tmp_path):
    file = tmp_path / "mine.py"
    file.write_text(
        "def train(seed, log):\n    print('shape [red] [2, 3]')\n    return 1 / 0\n", encoding="utf-8"
    )
    done = run("parrot", "--file", file)
    assert done.exit_code == 1
    assert "Line 3: ZeroDivisionError: division by zero" in done.output
    assert "shape [red] [2, 3]\n" in done.output


def test_unknown_names_and_missing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args, message in [
        (["nope"], "No exercise matches 'nope'"),
        (["the_"], "03_stuck_at_the_start, 12_the_parrot"),
        (["parrot"], "12_the_parrot.py"),
    ]:
        done = run(*args)
        assert done.exit_code == 2
        assert message in " ".join(done.output.split())
