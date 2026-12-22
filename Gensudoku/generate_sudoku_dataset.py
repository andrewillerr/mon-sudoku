#!/usr/bin/env python3
"""
generate_sudoku_dataset.py
===========================
Batch-generates Sudoku puzzles (each with a guaranteed UNIQUE solution)
across 5 difficulty levels using Algorithm 2 (Ates & Cavdur, 2025):
  Phase I  : ILP (PuLP + CBC) builds a full grid, first row = random permutation
  Phase II : dig holes + uniqueness check (bitmask + MRV, early exit)

Output CSV columns:
    id, difficulty, num_clues, puzzle, solution
(puzzle/solution = 81-char strings, row-major, '0' = blank)

Requirements:  pip install "pulp<3"

Usage
-----
# quick test
python3 generate_sudoku_dataset.py --per-level 10 --output test.csv

# 20,000 per level (100,000 total)
python3 generate_sudoku_dataset.py --per-level 20000 --output sudoku_dataset.csv

# custom counts, 8 workers, reproducible
python3 generate_sudoku_dataset.py --very-easy 5000 --easy 5000 --medium 5000 \
    --hard 5000 --very-hard 2000 --workers 8 --seed 42

Notes
-----
* With objective = 0, grid diversity comes from the first row, so there are at
  most 9! = 362,880 distinct solution grids. First rows are sampled WITHOUT
  replacement so no two puzzles share a solution (avoids train/test leakage).
  If you request more than 362,880 puzzles, first rows wrap around and a
  warning is printed.
* Rows are flushed after every puzzle: Ctrl+C keeps what was generated.
  Re-running with the same --output OVERWRITES the file.
* imap_unordered => rows are not ordered by difficulty; filter by the
  'difficulty' column.
"""

import argparse
import csv
import multiprocessing as mp
import os
import random
import time
from itertools import permutations

from sudoku_engine import generate_puzzle, flat_to_string

# Difficulty tiers: name -> (min_clues, max_clues)
DEFAULT_LEVELS = {
    "very_easy": (47, 55),
    "easy": (36, 46),
    "medium": (32, 35),
    "hard": (28, 31),
    "very_hard": (17, 27),
}


def _worker(args):
    """Runs in a worker process: generate one puzzle, return a CSV row."""
    idx, difficulty, lo, hi, seed, first_row = args
    rng = random.Random(seed)
    puzzle, solution, clues = generate_puzzle(lo, hi, rng, first_row)
    return (idx, difficulty, clues, flat_to_string(puzzle), flat_to_string(solution))


def build_job_list(counts, levels, seed=None):
    """
    Returns a list of (idx, difficulty, lo, hi, seed, first_row) tuples.
    Each puzzle gets its own RNG seed and a distinct first row.
    """
    master_rng = random.Random(seed if seed is not None else os.urandom(16))

    total = sum(counts.values())
    all_perms = list(permutations(range(1, 10)))  # 9! = 362,880
    master_rng.shuffle(all_perms)
    if total > len(all_perms):
        print(f"WARNING: requested {total} > {len(all_perms)} unique first rows; "
              f"some full solutions will repeat.")

    jobs = []
    idx = 0
    for difficulty, n in counts.items():
        lo, hi = levels[difficulty]
        for _ in range(n):
            puzzle_seed = master_rng.getrandbits(63)
            first_row = list(all_perms[idx % len(all_perms)])
            jobs.append((idx, difficulty, lo, hi, puzzle_seed, first_row))
            idx += 1
    return jobs


def _maybe_report(completed, total, t_start, every):
    if every <= 0:
        return
    if completed % every == 0 or completed == total:
        elapsed = time.time() - t_start
        rate = completed / elapsed if elapsed > 0 else 0
        remaining = (total - completed) / rate if rate > 0 else float("inf")
        print(f"  {completed}/{total} done "
              f"({rate:.1f} puzzles/sec, ~{remaining/60:.1f} min remaining)",
              flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a labeled Sudoku puzzle/solution dataset as CSV "
                    "(Algorithm 2: ILP + hole digging)."
    )
    parser.add_argument("--per-level", type=int, default=None,
                        help="Puzzles per difficulty level (overridden by --<level>).")
    parser.add_argument("--very-easy", type=int, default=None)
    parser.add_argument("--easy", type=int, default=None)
    parser.add_argument("--medium", type=int, default=None)
    parser.add_argument("--hard", type=int, default=None)
    parser.add_argument("--very-hard", type=int, default=None)
    parser.add_argument("--output", type=str, default="sudoku_dataset.csv",
                        help="Output CSV path (default: sudoku_dataset.csv)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Worker processes (default: all CPU cores)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Master seed for reproducible first rows / digging order")
    parser.add_argument("--progress-every", type=int, default=200,
                        help="Print a progress line every N completed puzzles")
    args = parser.parse_args()

    base = args.per_level if args.per_level is not None else 0
    counts = {
        "very_easy": args.very_easy if args.very_easy is not None else base,
        "easy": args.easy if args.easy is not None else base,
        "medium": args.medium if args.medium is not None else base,
        "hard": args.hard if args.hard is not None else base,
        "very_hard": args.very_hard if args.very_hard is not None else base,
    }
    total = sum(counts.values())
    if total == 0:
        parser.error("Nothing to generate -- specify --per-level N, or one or "
                     "more of --very-easy/--easy/--medium/--hard/--very-hard N")

    workers = args.workers or mp.cpu_count()
    print(f"Requested counts: {counts}  (total={total})")
    print(f"Using {workers} worker process(es). Output -> {args.output}")

    jobs = build_job_list(counts, DEFAULT_LEVELS, args.seed)

    t_start = time.time()
    completed = 0
    seen_solutions = set()
    seen_puzzles = set()
    dup_solutions = 0
    dup_puzzles = 0

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "difficulty", "num_clues", "puzzle", "solution"])
        f.flush()

        def handle(row):
            nonlocal completed, dup_solutions, dup_puzzles
            writer.writerow(row)
            f.flush()
            if row[4] in seen_solutions:
                dup_solutions += 1
            seen_solutions.add(row[4])
            if row[3] in seen_puzzles:
                dup_puzzles += 1
            seen_puzzles.add(row[3])
            completed += 1
            _maybe_report(completed, total, t_start, args.progress_every)

        if workers == 1:
            for job in jobs:
                handle(_worker(job))
        else:
            with mp.Pool(processes=workers) as pool:
                for row in pool.imap_unordered(_worker, jobs, chunksize=4):
                    handle(row)

    elapsed = time.time() - t_start
    print(f"\nDone. Wrote {completed} puzzles to {args.output} in {elapsed/60:.1f} min.")
    print(f"Duplicate solutions: {dup_solutions} | duplicate puzzles: {dup_puzzles}")


if __name__ == "__main__":
    main()