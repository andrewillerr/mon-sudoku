"""
Fast Sudoku engine: full-solution generation + unique-solution puzzle digging.
Uses bitmask row/col/box tracking and an MRV (minimum-remaining-values)
heuristic for both solving and solution-counting, which is dramatically
faster than a naive nested-loop backtracker -- especially important for
low-clue-count ("very hard") puzzles where uniqueness checking is the
expensive part.
"""

import random

FULL_MASK = 0x1FF  # bits 0-8 => digits 1-9


def _box_index(r, c):
    return (r // 3) * 3 + (c // 3)


def _bits(mask):
    """Yield each digit (1-9) set in the bitmask."""
    while mask:
        low = mask & (-mask)
        yield low.bit_length()
        mask ^= low


class Board:
    __slots__ = ("cells", "row_mask", "col_mask", "box_mask")

    def __init__(self):
        self.cells = [0] * 81
        self.row_mask = [0] * 9
        self.col_mask = [0] * 9
        self.box_mask = [0] * 9

    def load(self, flat):
        """flat: length-81 list/str of ints/chars, 0/'0' = empty."""
        for i in range(81):
            v = int(flat[i])
            if v:
                r, c = divmod(i, 9)
                self.place(r, c, v)

    def candidates_mask(self, r, c):
        used = self.row_mask[r] | self.col_mask[c] | self.box_mask[_box_index(r, c)]
        return FULL_MASK & ~used

    def place(self, r, c, d):
        bit = 1 << (d - 1)
        self.cells[r * 9 + c] = d
        self.row_mask[r] |= bit
        self.col_mask[c] |= bit
        self.box_mask[_box_index(r, c)] |= bit

    def remove(self, r, c, d):
        bit = 1 << (d - 1)
        self.cells[r * 9 + c] = 0
        self.row_mask[r] &= ~bit
        self.col_mask[c] &= ~bit
        self.box_mask[_box_index(r, c)] &= ~bit


def generate_full_solution(rng=None):
    """Return a random, fully-solved 9x9 board as a flat list of 81 ints."""
    rng = rng or random
    board = Board()
    # Row-major visitation order (NOT shuffled) -- only the digit order at
    # each cell is randomized. Shuffling cell visitation order as well
    # causes catastrophic backtracking blowup in practice.
    empties = [(r, c) for r in range(9) for c in range(9)]

    def backtrack(idx):
        if idx == 81:
            return True
        r, c = empties[idx]
        cand = board.candidates_mask(r, c)
        digits = list(_bits(cand))
        rng.shuffle(digits)
        for d in digits:
            board.place(r, c, d)
            if backtrack(idx + 1):
                return True
            board.remove(r, c, d)
        return False

    backtrack(0)
    return board.cells[:]


def count_solutions(flat_cells, limit=2):
    """
    Count solutions of a (possibly partial) board, stopping early once
    `limit` distinct solutions have been found. Uses an MRV heuristic:
    at each step it fills the empty cell with the fewest legal candidates,
    which prunes the search tree far more aggressively than scanning
    cells in row-major order.
    """
    board = Board()
    empties = []
    for i in range(81):
        v = flat_cells[i]
        if v:
            r, c = divmod(i, 9)
            board.place(r, c, v)
        else:
            empties.append(divmod(i, 9))
    empties = set(empties)

    count = 0

    def backtrack():
        nonlocal count
        if count >= limit:
            return
        if not empties:
            count += 1
            return

        best = None
        best_cand = 0
        best_len = 10
        for (r, c) in empties:
            cand = board.candidates_mask(r, c)
            length = bin(cand).count("1")
            if length == 0:
                return  # dead end, this branch has zero solutions
            if length < best_len:
                best_len = length
                best = (r, c)
                best_cand = cand
                if length == 1:
                    break

        r, c = best
        empties.discard((r, c))
        for d in _bits(best_cand):
            board.place(r, c, d)
            backtrack()
            board.remove(r, c, d)
            if count >= limit:
                empties.add((r, c))
                return
        empties.add((r, c))

    backtrack()
    return count


def dig_holes(full_board, target_clues, rng=None, max_clues_cap=81):
    """
    Starting from a complete solved board, remove cells one at a time
    (in random order) as long as the resulting puzzle still has a
    UNIQUE solution, stopping once `target_clues` clues remain (or once
    no more cells can safely be removed).

    Returns (puzzle_flat, actual_clue_count).
    """
    rng = rng or random
    puzzle = full_board[:]
    positions = list(range(81))
    rng.shuffle(positions)

    clues_left = 81
    for pos in positions:
        if clues_left <= target_clues:
            break
        r, c = divmod(pos, 9)
        saved = puzzle[pos]
        puzzle[pos] = 0

        if count_solutions(puzzle, limit=2) == 1:
            clues_left -= 1
        else:
            puzzle[pos] = saved  # restore, removing it breaks uniqueness

    return puzzle, clues_left


def generate_puzzle(min_clues, max_clues, rng=None):
    """
    Full pipeline: build a random solved board, then dig holes down to a
    random target clue-count in [min_clues, max_clues].
    Returns (puzzle_flat, solution_flat, clue_count).
    """
    rng = rng or random
    solution = generate_full_solution(rng)
    target = rng.randint(min_clues, max_clues)
    puzzle, clue_count = dig_holes(solution, target, rng)
    return puzzle, solution, clue_count


def flat_to_string(flat):
    return "".join(str(d) for d in flat)