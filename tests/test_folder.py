import json

import pytest
from typer.testing import CliRunner

from trainlings import cli
from trainlings.catalog import load_exercises
from trainlings.cli import app
from trainlings.folder import Progress, load_progress, save_progress, starting_text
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
    assert load_progress(tmp_path).done == set()
    save_progress(tmp_path, Progress(done={"12_the_parrot", "01_wont_settle"}))
    assert load_progress(tmp_path).done == {"01_wont_settle", "12_the_parrot"}
    assert [f.name for f in tmp_path.iterdir()] == [".trainlings.json"]  # no temporary file is left


@pytest.mark.parametrize(
    "damaged",
    [
        b"",
        b'{"done": ["01_wo',
        b"\xff\xfe\x00",
        b"null",
        b"[]",
        b"{}",
        b'{"done": 5}',
        b'{"done": [["x"]]}',
        b'{"done": [], "hints": 3}',
        b'{"done": [], "hints": {"x": "1"}}',
        b'{"done": [], "hints": {"x": -1}}',
    ],
)
def test_a_damaged_progress_file_does_not_crash(tmp_path, capsys, damaged):
    (tmp_path / ".trainlings.json").write_bytes(damaged)
    assert load_progress(tmp_path).done == set()
    assert "damaged" in capsys.readouterr().err
    assert (tmp_path / ".trainlings.json.bak").read_bytes() == damaged
    save_progress(tmp_path, Progress(done={"01_wont_settle"}))
    assert load_progress(tmp_path).done == {"01_wont_settle"}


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
    assert load_progress(tmp_path).done == set()
    run("1", passed=True)
    run("12", passed=True)
    run("1", passed=False)
    saved = json.loads((tmp_path / ".trainlings.json").read_text(encoding="utf-8"))
    assert saved == {"done": ["01_wont_settle", "12_the_parrot"], "hints": {}}


def test_another_file_does_not_count(run, tmp_path):
    (tmp_path / "try.py").touch()
    assert run("1", "--file", "try.py", passed=True).exit_code == 0
    assert load_progress(tmp_path).done == set()


def test_a_pass_is_still_a_pass_if_it_cannot_be_saved(run, tmp_path, monkeypatch):
    def full_disk(folder, progress):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "save_progress", full_disk)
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
    save_progress(tmp_path, Progress(done={"01_wont_settle", "03_stuck_at_the_start", "a_removed_exercise"}))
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
    save_progress(tmp_path, Progress(done={e.name for e in load_exercises()}))
    lines = show_list(tmp_path, monkeypatch)
    assert lines[0] == "trainlings 18/18 done"
    assert not any(" next " in line or " not started " in line for line in lines)


def test_list_in_a_folder_without_exercises_says_so(tmp_path, monkeypatch):
    assert "There are no exercises in this folder" in show_list(tmp_path, monkeypatch)[-1]


def hint(*args):
    return CliRunner().invoke(app, ["hint", *args])


def shown(output, exercise):
    """Which of the three hints are in the output, without looking at line breaks."""
    text = " ".join(output.split())
    return [number for number, h in enumerate(exercise.hints, 1) if " ".join(h.split()) in text]


def test_one_hint_at_a_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init(tmp_path)
    first, parrot = load_exercises()[0], load_exercises()[11]
    for expected in (1, 2, 3, 3):  # after the last hint, it stays the last hint
        done = hint("parrot")
        assert done.exit_code == 0
        assert shown(done.output, parrot) == [expected]
        assert f"Hint {expected} of 3" in done.output
    assert load_progress(tmp_path).hints == {"12_the_parrot": 3}
    assert shown(hint("1").output, first) == [1]  # every exercise has its own count


def test_a_pass_keeps_the_hints_and_a_hint_keeps_the_passes(run, tmp_path):
    hint("1")
    run("1", passed=True)
    hint("2")
    progress = load_progress(tmp_path)
    assert progress.done == {"01_wont_settle"}
    assert progress.hints == {"01_wont_settle": 1, "02_same_price": 1}


def test_progress_without_hints_is_fine(tmp_path):
    (tmp_path / ".trainlings.json").write_text('{"done": ["01_wont_settle"]}', encoding="utf-8")
    assert load_progress(tmp_path) == Progress(done={"01_wont_settle"})


def test_without_a_name_the_next_unsolved_exercise_is_used(run, tmp_path):
    save_progress(tmp_path, Progress(done={"01_wont_settle", "03_stuck_at_the_start"}))
    assert shown(hint().output, load_exercises()[1]) == [1]
    assert "Every house costs the same" in run(passed=False).output
    save_progress(tmp_path, Progress(done={e.name for e in load_exercises()}))
    assert "solved all exercises" in hint().output


def test_a_hint_outside_the_folder_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    done = hint("1")
    assert done.exit_code == 2
    assert "There is no file 01_wont_settle.py" in done.output
    assert list(tmp_path.iterdir()) == []


def reset(name, answer):
    return CliRunner().invoke(app, ["reset", name], input=answer)


@pytest.fixture
def parrot(tmp_path, monkeypatch):
    """The learner's file, with some work in it."""
    monkeypatch.chdir(tmp_path)
    init(tmp_path)
    file = tmp_path / "12_the_parrot.py"
    file.write_text("my work", encoding="utf-8")
    return file


def test_reset_brings_the_original_back_and_keeps_the_work(parrot, tmp_path):
    save_progress(tmp_path, Progress(done={"12_the_parrot"}, hints={"12_the_parrot": 2}))
    assert reset("parrot", "y\n").exit_code == 0
    assert parrot.read_text(encoding="utf-8") == starting_text(load_exercises()[11])
    assert (tmp_path / "12_the_parrot.py.bak").read_text(encoding="utf-8") == "my work"
    assert load_progress(tmp_path) == Progress({"12_the_parrot"}, {"12_the_parrot": 2})


@pytest.mark.parametrize("answer", ["n\n", "\n", ""])
def test_reset_changes_nothing_without_a_yes(parrot, tmp_path, answer):
    reset("parrot", answer)
    assert parrot.read_text(encoding="utf-8") == "my work"
    assert not (tmp_path / "12_the_parrot.py.bak").exists()


def test_a_second_reset_does_not_lose_the_backup(parrot, tmp_path):
    backup = tmp_path / "12_the_parrot.py.bak"
    reset("parrot", "y\n")
    assert "already the original" in reset("parrot", "y\n").output
    assert backup.read_text(encoding="utf-8") == "my work"
    parrot.write_text("new work", encoding="utf-8")
    assert "older backup" in reset("parrot", "n\n").output  # it warns before it replaces one
    assert backup.read_text(encoding="utf-8") == "my work"


def test_reset_without_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert reset("parrot", "y\n").exit_code == 2
    assert list(tmp_path.iterdir()) == []
