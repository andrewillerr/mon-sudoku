"""
Sudoku puzzle generation - Algorithm 2 (Ates & Cavdur, 2025) ฉบับไฟล์เดียว
  Phase I : Integer Linear Programming (PuLP + CBC)  สมการ (1)-(5), (17)
  Phase II: เจาะช่อง + ตรวจ uniqueness ด้วย backtracking (early exit)

ติดตั้ง:  pip install "pulp<3"
รัน:      python mathmodel.py 30 --seed 7
"""
import argparse
import random
import time

import pulp

N = 9
BOX = 3


# ---------------------------------------------------------------------------
# 1) ตรวจกฎพื้นฐาน (แทน "x solves S")
# ---------------------------------------------------------------------------
def is_valid(board, row, col, num):
    for i in range(N):
        if board[row][i] == num or board[i][col] == num:
            return False
    sr, sc = BOX * (row // BOX), BOX * (col // BOX)
    for i in range(BOX):
        for j in range(BOX):
            if board[sr + i][sc + j] == num:
                return False
    return True



# ---------------------------------------------------------------------------
# 3) ตรวจ uniqueness: นับคำตอบ ตัดจบทันทีเมื่อพบคำตอบที่ 2 (early exit)
#    เลือกช่องว่างที่มีตัวเลือกน้อยที่สุดก่อน (MRV) เพื่อให้เร็วกว่าเลือกช่องแรก
# ---------------------------------------------------------------------------
def _candidates(board, r, c):
    return [n for n in range(1, N + 1) if is_valid(board, r, c, n)]


def count_solutions(board, limit=2):
    """คืนจำนวนคำตอบ (นับสูงสุดถึง limit)"""
    best = None          # (จำนวนตัวเลือก, r, c, รายการตัวเลือก)
    for r in range(N):
        for c in range(N):
            if board[r][c] == 0:
                cand = _candidates(board, r, c)
                if not cand:
                    return 0                      # ทางตัน
                if best is None or len(cand) < best[0]:
                    best = (len(cand), r, c, cand)
                    if len(cand) == 1:
                        break
        if best is not None and best[0] == 1:
            break

    if best is None:                              # เต็มกระดาน = 1 คำตอบ
        return 1

    _, r, c, cand = best
    total = 0
    for num in cand:
        board[r][c] = num
        total += count_solutions(board, limit - total)
        board[r][c] = 0
        if total >= limit:                        # early exit (t > 1)
            break
    return total



def print_board(board):
    for r in range(N):
        if r % BOX == 0 and r:
            print("------+-------+------")
        row = []
        for c in range(N):
            if c % BOX == 0 and c:
                row.append("|")
            row.append(str(board[r][c]) if board[r][c] else ".")
        print(" ".join(row))



DIGITS = range(1, N + 1)
IDX = range(N)


# ---------------------------------------------------------------------------
# Phase I: โมเดล ILP
# ---------------------------------------------------------------------------
def build_phase1_model(rng, givens=None, random_objective=True):
    """
    ตัวแปร x[i][j][k] ∈ {0,1}   (=1 ถ้าช่อง (i,j) เป็นเลข k)
    สมการ (1) แถว, (2) หลัก, (3) ตารางย่อย 3x3, (4) หนึ่งช่องหนึ่งเลข
    สมการ (5) givens: บังคับค่าบางช่อง {(i, j, k)}

    ฟังก์ชันวัตถุประสงค์: ปัญหานี้เป็น feasibility problem
      - random_objective=True  : ใช้ค่าสัมประสิทธิ์สุ่มเพื่อให้ได้กระดานต่างกัน (ช้า ~3-17 s)
      - random_objective=False : objective = 0 (เร็ว ~0.05 s) ต้องสุ่มความต่างด้วย givens แทน
    """
    prob = pulp.LpProblem("Sudoku_Phase1", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (IDX, IDX, DIGITS), cat=pulp.LpBinary)

    # objective
    if random_objective:
        prob += pulp.lpSum(rng.random() * x[i][j][k]
                           for i in IDX for j in IDX for k in DIGITS)
    else:
        prob += 0 * x[0][0][1]          # feasibility only

    # (4) ทุกช่องมีเลขเดียว
    for i in IDX:
        for j in IDX:
            prob += pulp.lpSum(x[i][j][k] for k in DIGITS) == 1, f"cell_{i}_{j}"

    for k in DIGITS:
        # (1) แต่ละแถวมีเลข k เพียงตัวเดียว
        for i in IDX:
            prob += pulp.lpSum(x[i][j][k] for j in IDX) == 1, f"row_{i}_{k}"
        # (2) แต่ละหลักมีเลข k เพียงตัวเดียว
        for j in IDX:
            prob += pulp.lpSum(x[i][j][k] for i in IDX) == 1, f"col_{j}_{k}"
        # (3) แต่ละตารางย่อยมีเลข k เพียงตัวเดียว
        for p in range(BOX):
            for q in range(BOX):
                prob += pulp.lpSum(
                    x[BOX * p + a][BOX * q + b][k]
                    for a in range(BOX) for b in range(BOX)
                ) == 1, f"box_{p}_{q}_{k}"

    # (5) givens
    for (i, j, k) in (givens or []):
        prob += x[i][j][k] == 1, f"given_{i}_{j}_{k}"

    return prob, x


def solve_phase1(seed=None, givens=None, time_limit=60):
    """
    คืน (grid 9x9, เวลาที่ใช้ solver เป็นวินาที)

    ถ้าไม่ระบุ givens: ล็อกแถวแรกเป็น permutation สุ่มของ 1-9 (เสมือน givens ตามสมการ 5)
    แล้วใช้ objective = 0  ->  เร็วและได้กระดานต่างกันทุก seed
    ถ้าระบุ givens เอง: ใช้ objective สุ่มแทน เพื่อไม่ให้ชนกับ givens ของผู้ใช้
    """
    rng = random.Random(seed)
    if givens is None:
        perm = list(DIGITS)
        rng.shuffle(perm)
        givens = [(0, j, perm[j]) for j in IDX]
        random_objective = False
    else:
        random_objective = True
    prob, x = build_phase1_model(rng, givens, random_objective)

    t0 = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    elapsed = time.perf_counter() - t0

    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"Phase I ไม่พบคำตอบ: {pulp.LpStatus[prob.status]}")

    # (17)  v_ij = sum_k k * x_ijk  -> แปลงไบนารีกลับเป็นเลข 1-9
    grid = [[sum(k * round(pulp.value(x[i][j][k])) for k in DIGITS)
             for j in IDX] for i in IDX]
    return grid, elapsed


# ---------------------------------------------------------------------------
# Phase II: เจาะช่อง + ตรวจ uniqueness (เหมือนฉบับ backtracking)
# ---------------------------------------------------------------------------
def generate_sudoku_lp_steps(target_clues=30, seed=None, givens=None):
    rng = random.Random(seed)

    yield ("phase", "Phase I: ILP (PuLP/CBC)")
    x, t_lp = solve_phase1(seed, givens)
    yield ("solved", [row[:] for row in x], t_lp)

    yield ("phase", "Phase II: Removing numbers")
    z = [[1] * N for _ in IDX]
    y = [[1] * N for _ in IDX]
    positions = [(i, j) for i in IDX for j in IDX]
    rng.shuffle(positions)
    clues = N * N

    for i, j in positions:
        if clues <= target_clues:
            break
        z[i][j] = 0
        temp = [[x[a][b] if z[a][b] else 0 for b in IDX] for a in IDX]
        t = count_solutions(temp, limit=2)
        if t > 1:
            z[i][j] = 1
            yield ("restore", i, j, clues)
        elif t == 1:
            y[i][j] = z[i][j]
            clues -= 1
            yield ("remove", i, j, clues)

    puzzle = [[x[a][b] if y[a][b] else 0 for b in IDX] for a in IDX]
    yield ("done", puzzle, x, clues)


def generate_sudoku_lp(target_clues=30, seed=None, givens=None):
    """คืน (puzzle, solution, clues, เวลา Phase I, เวลา Phase II)"""
    t_lp = t_all = None
    t_start = time.perf_counter()
    for ev in generate_sudoku_lp_steps(target_clues, seed, givens):
        if ev[0] == "solved":
            t_lp = ev[2]
            t_phase2_start = time.perf_counter()
        elif ev[0] == "done":
            _, puzzle, solution, clues = ev
            t_phase2 = time.perf_counter() - t_phase2_start
    return puzzle, solution, clues, t_lp, t_phase2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clues", nargs="?", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    puzzle, solution, clues, t1, t2 = generate_sudoku_lp(args.clues, args.seed)
    print(f"Puzzle (clues = {clues})")
    print_board(puzzle)
    print("\nSolution")
    print_board(solution)
    print(f"\nPhase I (ILP/CBC) = {t1:.3f}s | Phase II (backtracking) = {t2:.3f}s")

    assert count_solutions([r[:] for r in puzzle], 2) == 1, "puzzle is not unique"
    print("[OK] unique solution verified")