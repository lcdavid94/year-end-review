#!/usr/bin/env python3
"""
Compare saved checkpoints on identical games, one column per table size.

Every checkpoint plays the same deals (same seeds) as one seat against rule-bot opponents (or random ones),
with greedy moves (the "hard" setting), so the differences between rows come from the models, not the cards.
Use it after a long run saved with --checkpoint-every to see which checkpoint is best and where training
stopped helping:

    python rl/train_ppo.py --save-dir runs/long --iterations 1000 --checkpoint-every 100 --eval-every 25
    python rl/compare_checkpoints.py runs/long

By default models/ppo.pt (the shipped model) is added as a baseline; checkpoints with the original
4-seat layout only play the table sizes they cover. Results are also written to <run dir>/compare.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.encoding import TABLE_SIZES, layout_for_dims  # noqa: E402

DEFAULT_BASELINE = ROOT_DIR / "models" / "ppo.pt"


def _evaluate_job(job: tuple[str, int, str, int, int]) -> tuple[str, int, float]:
    """Worker: one checkpoint at one table size. Runs in its own process."""
    path, table_size, opponent, matches, seed = job
    import torch

    torch.set_num_threads(1)  # many workers share the CPU; one thread each avoids oversubscription
    from rl.model import PolicyValueMLP
    from rl.train_ppo import evaluate_win_rate

    model = PolicyValueMLP.load(path, device="cpu")
    # The seed depends only on the table size, so every checkpoint plays the same deals.
    rate = evaluate_win_rate(model, opponent, table_size=table_size, num_matches=matches, seed=seed + table_size)
    return path, table_size, rate


def _checkpoint_paths(targets: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for target in targets:
        if target.is_dir():
            found = sorted(target.glob("ckpt_iter*.pt"))
            if not found:
                raise SystemExit(f"No ckpt_iter*.pt checkpoints in {target} (train with --checkpoint-every).")
            paths.extend(found)
        elif target.is_file():
            paths.append(target)
        else:
            raise SystemExit(f"Not found: {target}")
    return paths


def _sizes_for(path: Path, table_sizes: tuple[int, ...]) -> tuple[int, ...]:
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    layout = layout_for_dims(int(ckpt["obs_dim"]), int(ckpt["num_actions"]))
    return tuple(n for n in table_sizes if n <= layout.max_seats)


def compare(
    paths: list[Path],
    *,
    table_sizes: tuple[int, ...] = TABLE_SIZES,
    opponent: str = "heuristic",
    matches: int = 400,
    seed: int = 2024,
    workers: int | None = None,
) -> dict[str, dict[int, float]]:
    """{checkpoint path: {table size: win share}} on identical games."""
    jobs = [(str(p), n, opponent, matches, seed) for p in paths for n in _sizes_for(p, table_sizes)]
    results: dict[str, dict[int, float]] = {str(p): {} for p in paths}
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        done = map(_evaluate_job, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        done = pool.map(_evaluate_job, jobs)
    try:
        for path, n, rate in done:
            results[path][n] = rate
    finally:
        if workers != 1:
            pool.shutdown()
    return results


def format_table(results: dict[str, dict[int, float]], table_sizes: tuple[int, ...], matches: int) -> str:
    """Rows: checkpoints. Columns: win share per table size (fair share in the header), plus the average of
    win share / fair share over the sizes a checkpoint plays (1.00 = exactly fair)."""
    names = {path: _short_name(path) for path in results}
    width = max(12, *(len(n) for n in names.values()))
    header = f"{'checkpoint':<{width}}" + "".join(f"  {n}p ({100 / n:2.0f}%)" for n in table_sizes) + "   avg x fair"
    lines = [header, "-" * len(header)]
    for path, by_size in results.items():
        cells = "".join(f"  {by_size[n] * 100:8.1f}%" if n in by_size else f"  {'-':>9}" for n in table_sizes)
        ratio = _avg_ratio(by_size)
        lines.append(f"{names[path]:<{width}}{cells}   {ratio:9.2f}" if by_size else f"{names[path]:<{width}}{cells}")
    worst = max(1.96 * math.sqrt((1 / n) * (1 - 1 / n) / matches) for n in table_sizes)
    lines.append(f"({matches} matches per cell; luck alone moves a cell by up to about ±{worst * 100:.1f} points)")
    return "\n".join(lines)


def _avg_ratio(by_size: dict[int, float]) -> float:
    return sum(rate * n for n, rate in by_size.items()) / len(by_size) if by_size else 0.0


def _short_name(path: str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return p.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare checkpoints on identical games, per table size")
    parser.add_argument("targets", type=Path, nargs="+", help="Run folders (their ckpt_iter*.pt) and/or .pt files")
    parser.add_argument("--matches", type=int, default=400, help="Matches per checkpoint and table size")
    parser.add_argument("--opponent", choices=("heuristic", "random"), default="heuristic",
                        help="heuristic = the rule bot (default), random = random legal moves")
    parser.add_argument("--table-sizes", type=int, nargs="+", default=list(TABLE_SIZES))
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--workers", type=int, default=None, help="Parallel processes (default: CPU count - 1)")
    parser.add_argument("--no-baseline", action="store_true", help=f"Don't add {DEFAULT_BASELINE.name} as a baseline")
    args = parser.parse_args()

    paths = _checkpoint_paths(args.targets)
    if not args.no_baseline and DEFAULT_BASELINE.exists() and DEFAULT_BASELINE.resolve() not in {p.resolve() for p in paths}:
        paths.append(DEFAULT_BASELINE)
    table_sizes = tuple(args.table_sizes)

    print(f"Comparing {len(paths)} checkpoints vs {args.opponent} opponents, {args.matches} matches per table size...",
          flush=True)
    results = compare(paths, table_sizes=table_sizes, opponent=args.opponent, matches=args.matches,
                      seed=args.seed, workers=args.workers)
    print(format_table(results, table_sizes, args.matches))

    full = [p for p, by_size in results.items() if set(by_size) == set(table_sizes)]
    if full:
        best = max(full, key=lambda p: _avg_ratio(results[p]))
        print(f"Best over all table sizes: {_short_name(best)} (avg x fair {_avg_ratio(results[best]):.2f})")

    out_dir = next((t for t in args.targets if t.is_dir()), None)
    if out_dir is not None:
        out = out_dir / "compare.json"
        out.write_text(json.dumps({
            "opponent": args.opponent,
            "matches": args.matches,
            "seed": args.seed,
            "win_rates": {_short_name(p): {str(n): r for n, r in by_size.items()} for p, by_size in results.items()},
        }, indent=2), encoding="utf-8")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
