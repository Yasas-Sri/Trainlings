"""The commands that the learner types."""

import io
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console

from trainlings.catalog import Exercise, find_exercises, load_exercises
from trainlings.folder import Progress, load_progress, make_folder, save_progress, starting_text
from trainlings.grade import Result, grade

app = typer.Typer(no_args_is_help=True, add_completion=False)
Name = Annotated[
    str | None, typer.Argument(help="Number, name, or a part of the name. Without it: the next unsolved one")
]


@app.callback()
def main() -> None:
    """Small training runs that do not learn the right thing. Find out why."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # an old Windows terminal cannot show every character


@app.command()
def init(
    folder: Annotated[Path, typer.Argument(help="Where to put the exercises")] = Path("my-trainlings"),
) -> None:
    """Make your folder with all exercises. Files that are already there stay as they are."""
    try:
        made = make_folder(folder)
    except OSError as error:
        _stop(f"Cannot write to {folder}: {error.strerror}")
    typer.echo(f"Copied {made} exercises to {folder}")
    if kept := len(load_exercises()) - made:
        typer.echo(f"Kept {kept} files that were already there.")
    typer.echo(f"\nNext:\n  cd {folder}\n  trainlings run 1")


@app.command()
def run(
    name: Name = None,
    file: Annotated[Path | None, typer.Option(help="Your file, if it is not in this folder")] = None,
) -> None:
    """Train your file once and see if the model really works."""
    exercise = _find(name)
    file = file or Path(f"{exercise.name}.py")
    if not file.is_file():
        _stop(f"There is no file {file}. Go to the folder with your exercises, or use --file PATH.")
    # No markup and no highlighting: learner text can contain [brackets].
    console = Console(markup=False, highlight=False)
    console.print(f"{exercise.name[:2]}  {exercise.title}  ({exercise.topic})", style="bold")
    console.print(f"{exercise.story}\n")
    with console.status("Training ..."):
        result = grade(exercise, file)
    _show(console, exercise, result)
    if result.passed and file.name == f"{exercise.name}.py":  # a pass with some other file does not count
        progress = load_progress(file.parent)
        progress.done.add(exercise.name)
        _save(file.parent, progress)
    raise typer.Exit(0 if result.passed else 1)


@app.command()
def hint(name: Name = None) -> None:
    """Show the next hint, one at a time."""
    exercise = _find(name)
    _own_file(exercise)
    progress = load_progress(Path())
    total = len(exercise.hints)
    number = min(progress.hints.get(exercise.name, 0) + 1, total)
    progress.hints[exercise.name] = number
    console = Console(markup=False, highlight=False)
    console.print(f"{exercise.name[:2]}  {exercise.title}", style="bold")
    console.print(f"Hint {number} of {total}: {exercise.hints[number - 1]}")
    _save(Path(), progress)


@app.command("list")
def list_exercises() -> None:
    """Show all exercises and what you have solved."""
    exercises = load_exercises()
    solved = load_progress(Path()).done
    todo = [e.name for e in exercises if e.name not in solved]
    console = Console(markup=False, highlight=False)
    console.print(f"trainlings   {len(exercises) - len(todo)}/{len(exercises)} done", style="bold")
    for topic in dict.fromkeys(e.topic for e in exercises):
        console.print(f"\n{topic}", style="bold")
        for e in exercises:
            if e.topic == topic:
                if e.name not in todo:
                    status, style = "done", "green"
                elif e.name == todo[0]:
                    status, style = "next", "yellow"
                else:
                    status, style = "not started", "dim"
                console.print(f"  {e.name[:2]}  {status:<11}  {e.title}", style=style)
    if not any(Path(f"{e.name}.py").exists() for e in exercises):
        console.print("\nThere are no exercises in this folder. To get them, run: trainlings init")


@app.command()
def reset(name: Annotated[str, typer.Argument(help="Number, name, or a part of the name")]) -> None:
    """Bring back the original file. Your version is kept as a .bak file."""
    exercise = _find(name)
    file = _own_file(exercise)
    original = starting_text(exercise)
    if file.read_text(encoding="utf-8", errors="replace") == original:
        typer.echo(f"{file} is already the original. Nothing changed.")
        return
    backup = file.with_name(f"{file.name}.bak")
    warning = f" This replaces the older backup {backup}." if backup.exists() else ""
    if not typer.confirm(f"Your version of {file} moves to {backup}.{warning} Go on?"):
        typer.echo("Nothing changed.")
        return
    try:
        file.replace(backup)
        file.write_text(original, encoding="utf-8")
    except OSError as error:
        _stop(f"Cannot write {file}: {error.strerror}")
    typer.echo(f"{file} is the original again. Your version is in {backup}")


def _show(console: Console, exercise: Exercise, result: Result) -> None:
    if result.printed:
        console.print("Your file printed:", style="bold")
        print(result.printed.rstrip("\n") + "\n")
    if result.losses:
        console.print(f"training loss   {result.losses[0]:.4g} -> {result.losses[-1]:.4g}")
    if result.score is not None:
        console.print(f"real score      {result.score:.4g}   {exercise.metric}")
    goal = "at least" if exercise.higher_is_better else "at most"
    console.print(f"to pass         {goal} {exercise.pass_mark}\n")
    if result.error:
        console.print(f"✗ {result.error}", style="red")
    elif not result.passed:
        console.print("✗ Not yet. The real score does not reach the pass mark.", style="red")
    if result.passed:
        console.print("✓ Passed. Your model works with two different seeds.", style="green")
    elif result.seed == 1:
        console.print("It passed with seed 0, but not with seed 1. A real fix works with both.")


def _own_file(exercise: Exercise) -> Path:
    file = Path(f"{exercise.name}.py")
    if not file.is_file():
        _stop(f"There is no file {file}. Go to the folder with your exercises.")
    return file


def _save(folder: Path, progress: Progress) -> None:
    try:
        save_progress(folder, progress)
    except OSError as error:
        typer.echo(f"Could not save your progress: {error.strerror}", err=True)


def _find(text: str | None) -> Exercise:
    if text is None:
        solved = load_progress(Path()).done
        for exercise in load_exercises():
            if exercise.name not in solved:
                return exercise
        _stop("You have solved all exercises. To open one again, give its name or number.")
    found = find_exercises(text)
    if not found:
        _stop(f"No exercise matches '{text}'. Use a number, a name, or a part of a name.")
    if len(found) > 1:
        _stop(f"'{text}' matches more than one exercise: {', '.join(e.name for e in found)}")
    return found[0]


def _stop(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(2)
