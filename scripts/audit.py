"""Prototype grader. Proves that every exercise is fair before a learner sees it.

    uv run python scripts/audit.py                    all exercises, 3 seeds
    uv run python scripts/audit.py parrot --seeds 5   one exercise, 5 seeds

For every exercise and every seed:
    broken  the file the learner gets          must FAIL, without crashing
    fix     the main solution                  must PASS
    alt     other correct solutions            must PASS
    decoy   things people try that do not fix  must FAIL

M1 moves this logic into the package. Keep this file until `trainlings audit` gives the same table.
"""

import argparse
import sys
import time
import tomllib
import types
from pathlib import Path

import torch

EXERCISES = Path(__file__).parents[1] / "src" / "trainlings" / "exercises"
MAX_SECONDS = 20


def load(source: str, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def apply(source: str, edits: list[list[str]], where: str) -> str:
    for find, replace in edits:
        if source.count(find) != 1:
            raise SystemExit(f"{where}: edit must match exactly once, matched {source.count(find)}: {find!r}")
        source = source.replace(find, replace)
    return source


def run(source: str, evaluate, seed: int):
    """Train and score one version of the exercise. Returns score, seconds, losses, error."""
    losses: list[float] = []
    start = time.perf_counter()
    torch.manual_seed(seed)
    try:
        exercise = load(source, "exercise")
        result = exercise.train(seed, lambda step, loss: losses.append(float(torch.as_tensor(loss).detach())))
        with torch.no_grad():  # only the scoring runs without gradients, never the training
            score = float(evaluate(exercise, result, seed))
    except Exception as error:
        return None, time.perf_counter() - start, losses, repr(error)[:160]
    return score, time.perf_counter() - start, losses, ""


def audit(folder: Path, seeds: int) -> bool:
    meta = tomllib.loads((folder / "exercise.toml").read_text())
    source = (folder / "exercise.py").read_text()
    evaluate = load((folder / "check.py").read_text(), "check").evaluate
    bar, higher = meta["pass"], meta.get("higher_is_better", True)
    fair = True
    print(f"\n{folder.name}  [{meta['metric']} {'>=' if higher else '<='} {bar}]")
    for v in [{"kind": "broken", "name": "as shipped", "edits": []}, *meta["variant"]]:
        should_pass = v["kind"] in ("fix", "alt")
        rows = [
            run(apply(source, v["edits"], f"{folder.name}/{v['name']}"), evaluate, s) for s in range(seeds)
        ]
        passed = [s is not None and (s >= bar if higher else s <= bar) for s, *_ in rows]  # nan never passes
        crash = next((r[3] for r in rows if r[3]), "")
        slowest = max(r[1] for r in rows)
        ok = all(p == should_pass for p in passed) and not crash and slowest <= MAX_SECONDS
        fair &= ok
        scores = " ".join("crash" if r[0] is None else f"{r[0]:.3f}" for r in rows)
        losses = rows[0][2]
        curve = f"loss {losses[0]:.2f} -> {sum(losses[-10:]) / len(losses[-10:]):.4f}" if losses else ""
        mark = "ok " if ok else "BAD"
        print(f"  {mark} {v['kind']:<6} {v['name']:<41} {scores}  {slowest:4.1f}s  {curve} {crash}")
    return fair


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)  # same result everywhere, and it never freezes a laptop
    folders = sorted(f for f in EXERCISES.iterdir() if (f / "exercise.toml").exists())
    folders = [f for f in folders if not args.names or any(n in f.name for n in args.names)]
    if not folders:
        sys.exit("no exercise matches")
    unfair = [f.name for f in folders if not audit(f, args.seeds)]
    print(
        f"\n{len(folders) - len(unfair)}/{len(folders)} exercises are fair"
        + (f". Fix: {', '.join(unfair)}" if unfair else "")
    )
    sys.exit(bool(unfair))
