import json

import pytest
from typer.testing import CliRunner

from trainlings import cli
from trainlings.catalog import load_exercises
from trainlings.cli import app
from trainlings.folder import load_done, save_done
from trainlings.grade import Result


def init(*args):
    return CliRunner().invoke(app, ["init", *map(str, args)])


def test_init_copies_every_exercise_with_the_story_on_top(tmp_path):
    folder = tmp_path / "new" / "mine"
    done = init(folder)
    assert done.exit_code == 0
    assert "18 exercises" in done.output
    assert len(list(folder.iterdir())) == 18
    for e in load_exercises():
        text = (folder / f"{e.name}.py").read_text(encoding="utf-8")
        source = (e.folder / "exercise.py").read_text(encoding="utf-8")
        assert text.endswith("\n\n" + source)
        top = text.removesuffix(source).strip().splitlines()
        assert all(line.startswith("#") and len(line) <= 100 for line in top)
        words = " ".join(line.removeprefix("#").strip() for line in top)
        assert e.title in words
        assert " ".join(e.story.split()) in words
        compile(text, e.name, "exec")


def test_the_default_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert init().exit_code == 0
    assert (tmp_path / "my-trainlings" / "12_the_parrot.py").is_file()


def test_init_again_never_touches_the_learners_work(tmp_path):
    init(tmp_path)
    (tmp_path / "01_wont_settle.py").write_text("my work", encoding="utf-8")
    (tmp_path / "12_the_parrot.py").unlink()
    done = init(tmp_path)
    assert done.exit_code == 0
    assert "17" in done.output
    assert (tmp_path / "01_wont_settle.py").read_text(encoding="utf-8") == "my work"
    assert (tmp_path / "12_the_parrot.py").is_file()


def test_a_file_is_in_the_way(tmp_path):
    (tmp_path / "taken").touch()
    done = init(tmp_path / "taken")
    assert done.exit_code == 2
    assert "Cannot write to" in done.output


def test_progress_is_remembered(tmp_path):
    assert load_done(tmp_path) == set()
    save_done(tmp_path, {"12_the_parrot", "01_wont_settle"})
    assert load_done(tmp_path) == {"01_wont_settle", "12_the_parrot"}
    assert [f.name for f in tmp_path.iterdir()] == [".trainlings.json"]  # no temporary file is left


@pytest.mark.parametrize(
    "damaged",
    [b"", b'{"done": ["01_wo', b"\xff\xfe\x00", b"[]", b"{}", b'{"done": 5}', b'{"done": [["x"]]}', b"null"],
)
def test_a_damaged_progress_file_does_not_crash(tmp_path, capsys, damaged):
    (tmp_path / ".trainlings.json").write_bytes(damaged)
    assert load_done(tmp_path) == set()
    assert "damaged" in capsys.readouterr().err
    assert (tmp_path / ".trainlings.json.bak").read_bytes() == damaged
    save_done(tmp_path, {"01_wont_settle"})
    assert load_done(tmp_path) == {"01_wont_settle"}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init(tmp_path)

    def run(*args, passed):
        result = Result(passed, seed=1, score=0.5, losses=[], printed="", error=None, seconds=1.0)
        monkeypatch.setattr(cli, "grade", lambda exercise, file: result)
        return CliRunner().invoke(app, ["run", *args])

    return run


def test_a_pass_is_saved_and_a_later_fail_does_not_remove_it(run, tmp_path):
    run("1", passed=False)
    assert load_done(tmp_path) == set()
    run("1", passed=True)
    run("12", passed=True)
    run("1", passed=False)
    saved = json.loads((tmp_path / ".trainlings.json").read_text(encoding="utf-8"))
    assert saved == {"done": ["01_wont_settle", "12_the_parrot"]}


def test_another_file_does_not_count(run, tmp_path):
    (tmp_path / "try.py").touch()
    assert run("1", "--file", "try.py", passed=True).exit_code == 0
    assert load_done(tmp_path) == set()


def test_a_pass_is_still_a_pass_if_it_cannot_be_saved(run, tmp_path, monkeypatch):
    def full_disk(folder, done):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "save_done", full_disk)
    done = run("1", passed=True)
    assert done.exit_code == 0
    assert "No space left on device" in done.output


def show_list(folder, monkeypatch):
    monkeypatch.chdir(folder)
    done = CliRunner().invoke(app, ["list"])
    assert done.exit_code == 0
    return [" ".join(line.split()) for line in done.output.splitlines() if line.strip()]


def test_list_shows_done_next_and_not_started_by_topic(tmp_path, monkeypatch):
    init(tmp_path)
    save_done(tmp_path, {"01_wont_settle", "03_stuck_at_the_start", "a_removed_exercise"})
    lines = show_list(tmp_path, monkeypatch)
    assert lines[0] == "trainlings 2/18 done"
    assert lines[1:5] == [
        "loop",
        "01 done The loss that will not settle",
        "02 next Every house costs the same",
        "03 done Stuck just below ln(100)",
    ]
    assert [line for line in lines if line in {e.topic for e in load_exercises()}] == [
        "loop",
        "data",
        "transformers",
        "finetuning",
    ]
    assert sum(" next " in line for line in lines) == 1
    assert sum(" not started " in line for line in lines) == 15


def test_list_when_everything_is_solved(tmp_path, monkeypatch):
    init(tmp_path)
    save_done(tmp_path, {e.name for e in load_exercises()})
    lines = show_list(tmp_path, monkeypatch)
    assert lines[0] == "trainlings 18/18 done"
    assert not any(" next " in line or " not started " in line for line in lines)


def test_list_in_a_folder_without_exercises_says_so(tmp_path, monkeypatch):
    assert "There are no exercises in this folder" in show_list(tmp_path, monkeypatch)[-1]
