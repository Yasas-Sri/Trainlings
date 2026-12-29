import tomllib

from trainlings.catalog import EXERCISES, load_exercises


def test_every_exercise_is_loaded_in_order():
    names = [e.name for e in load_exercises()]
    assert names
    assert names == sorted(f.parent.name for f in EXERCISES.glob("*/exercise.toml"))


def test_fields_match_the_files():
    for e in load_exercises():
        meta = tomllib.loads((e.folder / "exercise.toml").read_text(encoding="utf-8"))
        assert (e.title, e.story, e.topic) == (meta["title"], meta["story"], meta["topic"])
        assert (e.metric, e.pass_mark, e.why) == (meta["metric"], meta["pass"], meta["why"])
        assert list(e.hints) == meta["hints"]
        assert [(v.kind, v.name) for v in e.variants] == [(v["kind"], v["name"]) for v in meta["variant"]]
        assert [[list(edit) for edit in v.edits] for v in e.variants] == [v["edits"] for v in meta["variant"]]


def test_higher_is_better_unless_the_file_says_no():
    found = {e.higher_is_better for e in load_exercises()}
    assert found == {True, False}
    for e in load_exercises():
        meta = tomllib.loads((e.folder / "exercise.toml").read_text(encoding="utf-8"))
        assert e.higher_is_better == meta.get("higher_is_better", True)
