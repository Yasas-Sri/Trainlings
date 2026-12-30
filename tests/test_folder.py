from typer.testing import CliRunner

from trainlings.catalog import load_exercises
from trainlings.cli import app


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
