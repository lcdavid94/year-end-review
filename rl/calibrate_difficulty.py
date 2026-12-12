#!/usr/bin/env python3
"""
Measure how strong each difficulty plays, per table size, against rule bots.

All difficulties play the same model (models/ppo.pt) with different randomness (nn_agent.PlayStyle). This
plays one seat with each style against table_size - 1 rule bots, on the same deals for every style, and
prints the win share per table size, the average of win share / fair share ("x fair", 1.00 = an average
seat), and how often the style chose a move that knocked itself out (per 100 of its moves).

    python rl/calibrate_difficulty.py                      # the shipped difficulties
    python rl/calibrate_difficulty.py --styles t1.4,r0.3 r0.5,b greedy
                                                           # candidates: tN = temperature, rN = random
                                                           # move share, b = block self-knockouts,
                                                           # greedy = always the top move
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rl.encoding import TABLE_SIZES  # noqa: E402
from rl.nn_agent import DIFFICULTY_DEFAULTS, MODEL_FILE, MODELS_DIR, PlayStyle  # noqa: E402


def parse_style(text: str) -> PlayStyle:
    """'t1.4,r0.3,b' -> PlayStyle(temperature=1.4, random_move_share=0.3, block_self_defeating=True)."""
    temperature, share, greedy, block = 1.0, 0.0, False, False
    for part in text.split(","):
        part = part.strip()
        if part == "greedy":
            greedy = True
        elif part == "b":
            block = True
        elif part[:1] == "t":
            temperature = float(part[1:])
        elif part[:1] == "r":
            share = float(part[1:])
        else:
            raise ValueError(f"Unknown style part {part!r} (use tN, rN, b or greedy)")
    return PlayStyle(temperature=temperature, greedy=greedy, random_move_share=share, block_self_defeating=block)


def _job(job: tuple[str, PlayStyle, str, int, int, int]) -> tuple[str, int, float, int, int]:
    """Worker: one style at one table size. Runs in its own process."""
    name, style, model_path, table_size, matches, seed = job
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed + table_size)  # the model's sampling too, so reruns give the same numbers
    from rl.model import PolicyValueMLP
    from rl.train_ppo import evaluate_win_rate

    model = PolicyValueMLP.load(model_path, device="cpu")
    stats: dict[str, int] = {}
    rate = evaluate_win_rate(model, "heuristic", table_size=table_size, num_matches=matches,
                             seed=seed + table_size, style=style, stats=stats)
    return name, table_size, rate, stats.get("moves", 0), stats.get("self_defeating", 0)


def calibrate(
    styles: dict[str, PlayStyle],
    *,
    model_path: Path = MODELS_DIR / MODEL_FILE,
    table_sizes: tuple[int, ...] = TABLE_SIZES,
    matches: int = 400,
    seed: int = 4242,
    workers: int | None = None,
) -> dict[str, dict[int, tuple[float, int, int]]]:
    """{style name: {table size: (win share, moves, self-defeating moves)}} on identical deals."""
    jobs = [(name, style, str(model_path), n, matches, seed) for name, style in styles.items() for n in table_sizes]
    results: dict[str, dict[int, tuple[float, int, int]]] = {name: {} for name in styles}
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        for name, n, rate, moves, bad in map(_job, jobs):
            results[name][n] = (rate, moves, bad)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name, n, rate, moves, bad in pool.map(_job, jobs):
                results[name][n] = (rate, moves, bad)
    return results


def format_results(results: dict[str, dict[int, tuple[float, int, int]]], table_sizes: tuple[int, ...],
                   matches: int) -> str:
    width = max(12, *(len(name) for name in results))
    header = (f"{'style':<{width}}" + "".join(f"  {n}p ({100 / n:2.0f}%)" for n in table_sizes)
              + "   x fair   self-KO/100")
    lines = [header, "-" * len(header)]
    for name, by_size in results.items():
        cells = "".join(f"  {by_size[n][0] * 100:8.1f}%" for n in table_sizes)
        ratio = sum(by_size[n][0] * n for n in table_sizes) / len(table_sizes)
        moves = sum(v[1] for v in by_size.values())
        bad = sum(v[2] for v in by_size.values())
        lines.append(f"{name:<{width}}{cells}   {ratio:6.2f}   {100 * bad / max(1, moves):11.2f}")
    worst = max(1.96 * math.sqrt((1 / n) * (1 - 1 / n) / matches) for n in table_sizes)
    lines.append(f"({matches} matches per cell vs rule bots; luck alone moves a cell by up to about ±{worst * 100:.1f} points)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure each difficulty's strength per table size")
    parser.add_argument("--styles", nargs="+", help="Candidate styles instead of the shipped difficulties")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / MODEL_FILE)
    parser.add_argument("--matches", type=int, default=400, help="Matches per style and table size")
    parser.add_argument("--table-sizes", type=int, nargs="+", default=list(TABLE_SIZES))
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    styles = {s: parse_style(s) for s in args.styles} if args.styles else dict(DIFFICULTY_DEFAULTS)
    table_sizes = tuple(args.table_sizes)
    print(f"Measuring {len(styles)} styles with {args.model}, {args.matches} matches per table size...", flush=True)
    results = calibrate(styles, model_path=args.model, table_sizes=table_sizes, matches=args.matches,
                        seed=args.seed, workers=args.workers)
    print(format_results(results, table_sizes, args.matches))


if __name__ == "__main__":
    main()
