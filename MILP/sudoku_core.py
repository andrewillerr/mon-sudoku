# -*- coding: utf-8 -*-
"""
sudoku_core.py
==============
แกนหลักของโปรแกรมสร้างปริศนาซูโดกุ อ้างอิงจากบทความ:

    Ates, T., & Cavdur, F. (2025). Sudoku puzzle generation using
    mathematical programming and heuristics: Puzzle construction and
    game development. Expert Systems With Applications, 282, 127710.

โมดูลนี้ implement 2 ส่วนตามบทความ:

1) SudokuMathProgram  -> โปรแกรมเชิงเส้นจำนวนเต็ม (Linear-Integer Program)
   ที่ใช้สมการ (1)-(5) และ (9)-(22) ของบทความ เพื่อ "สร้างตารางคำตอบ" และ
   "เลือกช่องที่จะแสดงเป็นโจทย์" พร้อมกันในโมเดลเดียว โดยใช้ไลบรารี PuLP
   (แก้ปัญหาด้วย CBC solver ซึ่งเป็นโอเพนซอร์ส แทน LINGO ที่ใช้ในบทความ)

2) ตัวตรวจสอบ Unique Solution ด้วย Backtracking (พร้อมขั้นตอนเพิ่มเบาะแส
   แบบเดียวกับแนวคิดใน Algorithm 2 ของบทความ เฟสที่ 2 "create puzzle" /
   "uniqueness condition check")

หมายเหตุสำคัญเกี่ยวกับการตีความสมการ (แจ้งให้ผู้ใช้ทราบอย่างตรงไปตรงมา):

  - Eq.(13) ในบทความเขียนเป็นความ "เท่ากับ" (u_ijk = x_ijk + y_ij - 1)
    แต่ถ้าใช้ความเท่ากับตรงตัว จะทำให้ u ติดลบได้เมื่อ x=y=0 ซึ่งขัดกับ
    โดเมน binary ใน Eq.(21) และทำให้โมเดลไม่มีคำตอบ (infeasible) เกือบทุกกรณี
    ในโค้ดนี้จึงใช้รูปแบบ "AND-linearization" มาตรฐานแทน คือ
        u_ijk >= x_ijk + y_ij - 1      (แทน Eq.13)
        u_ijk <= x_ijk                  (Eq.14)
        u_ijk <= y_ij                   (Eq.15)
    ซึ่งเป็นวิธี linearize พจน์กำลังสอง x*y ที่ถูกต้องตามเจตนาของ Eq.(12)
    เดิม และให้ผลลัพธ์ u_ijk = x_ijk * y_ij ทุกกรณีเมื่อ x,y เป็น binary จริง

  - ป้ายกำกับตัวห้อย C/R/S ใน Eq.(9)-(11) ในต้นฉบับดูจะสลับกับทิศทางผลรวม
    (Eq.9 รวมตาม j แต่ติดป้าย C, Eq.10 รวมตาม i แต่ติดป้าย R) โค้ดนี้จึง
    ยึดตามความหมายเชิงฟังก์ชัน: Eq.(9)=ขอบเขตต่อแถว, Eq.(10)=ขอบเขตต่อ
    คอลัมน์, Eq.(11)=ขอบเขตต่อตารางย่อย ซึ่งสอดคล้องกับที่บทความอธิบายไว้
    เป็นภาษาก่อนสมการ ("...limit the shown elements in each column, row
    and sub-matrix, respectively")
"""

import random
import time

N = 9        # ขนาดตาราง (9x9)
BOX = 3      # ขนาดตารางย่อย (3x3)


# ---------------------------------------------------------------------------
# ส่วนที่ 1: โปรแกรมเชิงเส้นจำนวนเต็ม (Eq. 1-5, 9-22)
# ---------------------------------------------------------------------------
class SudokuMathProgram:
    """สร้างและแก้ MILP ตามสมการ (1)-(5) และ (9)-(22) ของบทความ

    log(msg: str) จะถูกเรียกทีละบรรทัดตามลำดับที่แต่ละสมการถูกเพิ่มเข้าโมเดล
    เพื่อให้ GUI แสดงกระบวนการสร้างทีละขั้นตอน / ทีละสมการได้อย่างชัดเจน
    """

    def __init__(self, log=print):
        self.log = log

    def build_and_solve(
        self,
        n_min_row, n_max_row,
        n_min_col, n_max_col,
        n_min_box, n_max_box,
        n_min_k, n_max_k,
        n_seed=5,
        time_limit=90,
        seed=None,
        on_seed=None,
    ):
        """
        on_seed: callback ที่เรียกทันทีหลังตัดสินใจ Eq.(5) (ก่อนเรียก solver
        ซึ่งอาจใช้เวลานาน) รับ list ของ (i, j, k) ที่ถูกกำหนดค่าเริ่มต้น
        ใช้สำหรับให้ GUI วาดตัวเลขที่ "รู้แน่นอนแล้ว" ขึ้นจอได้ทันที
        ก่อนที่ solver จะเริ่มทำงานจริง
        """
        try:
            import pulp
        except ImportError as exc:
            raise ImportError(
                "ไม่พบไลบรารี PuLP กรุณาติดตั้งก่อนด้วยคำสั่ง: pip install pulp"
            ) from exc

        rng = random.Random(seed)
        idx = range(1, N + 1)

        self.log("=" * 64)
        self.log("STEP 0 | กำหนดตัวแปรตัดสินใจ (Decision Variables)")
        prob = pulp.LpProblem("Sudoku_MP_Ates_Cavdur_2025", pulp.LpMinimize)

        x = {(i, j, k): pulp.LpVariable(f"x_{i}_{j}_{k}", cat="Binary")
             for i in idx for j in idx for k in idx}
        self.log(f"  x[i,j,k]  : {len(x):4d} ตัวแปร (binary) — x=1 คือช่อง (i,j) มีค่า k")

        y = {(i, j): pulp.LpVariable(f"y_{i}_{j}", cat="Binary")
             for i in idx for j in idx}
        self.log(f"  y[i,j]    : {len(y):4d} ตัวแปร (binary) — y=1 คือช่อง (i,j) ถูกแสดงในโจทย์")

        u = {(i, j, k): pulp.LpVariable(f"u_{i}_{j}_{k}", cat="Binary")
             for i in idx for j in idx for k in idx}
        self.log(f"  u[i,j,k]  : {len(u):4d} ตัวแปร (binary) — ตัวแปรเสริม linearize x*y")

        v = {(i, j): pulp.LpVariable(f"v_{i}_{j}", lowBound=0, upBound=N, cat="Integer")
             for i in idx for j in idx}
        self.log(f"  v[i,j]    : {len(v):4d} ตัวแปร (integer 0-9) — เลขจริงที่แสดงในช่อง (i,j)")
        total_vars = len(x) + len(y) + len(u) + len(v)
        self.log(f"  รวม {total_vars} ตัวแปร (บทความรายงานไว้ 1620 ตัวแปร สำหรับ n=9)")

        # ---------------- Eq. (1) : row constraint ----------------
        self.log("-" * 64)
        self.log("EQ.(1) | แต่ละแถว i ต้องมีเลข k ปรากฏพอดี 1 ครั้ง : Σ_j x_ijk = 1")
        for i in idx:
            for k in idx:
                prob += pulp.lpSum(x[i, j, k] for j in idx) == 1
        self.log(f"        -> เพิ่ม {N * N} constraints")

        # ---------------- Eq. (2) : column constraint --------------
        self.log("EQ.(2) | แต่ละคอลัมน์ j ต้องมีเลข k ปรากฏพอดี 1 ครั้ง : Σ_i x_ijk = 1")
        for j in idx:
            for k in idx:
                prob += pulp.lpSum(x[i, j, k] for i in idx) == 1
        self.log(f"        -> เพิ่ม {N * N} constraints")

        # ---------------- Eq. (3) : sub-matrix constraint -----------
        self.log("EQ.(3) | แต่ละตารางย่อย 3x3 ต้องมีเลข k ปรากฏพอดี 1 ครั้ง")
        for k in idx:
            for p in range(1, BOX + 1):
                for q in range(1, BOX + 1):
                    i0 = (p - 1) * BOX + 1
                    j0 = (q - 1) * BOX + 1
                    prob += pulp.lpSum(
                        x[i, j, k]
                        for i in range(i0, i0 + BOX)
                        for j in range(j0, j0 + BOX)
                    ) == 1
        self.log(f"        -> เพิ่ม {N * BOX * BOX} constraints")

        # ---------------- Eq. (4) : cell-fill constraint ------------
        self.log("EQ.(4) | ทุกช่อง (i,j) ต้องมีค่าเดียวเท่านั้น : Σ_k x_ijk = 1")
        for i in idx:
            for j in idx:
                prob += pulp.lpSum(x[i, j, k] for k in idx) == 1
        self.log(f"        -> เพิ่ม {N * N} constraints")

        # ---------------- Eq. (5) : givens (random seed) ------------
        self.log("EQ.(5) | กำหนดค่าเริ่มต้น (givens) บางช่องแบบสุ่ม เพื่อให้ได้ตาราง"
                  "คำตอบที่หลากหลายในแต่ละครั้งที่รัน (เช่นเดียวกับตัวอย่าง x111=1,"
                  " x552=1, x993=1 ในบทความ)")
        seed_cells = []
        used_rows, used_cols, used_boxes = set(), set(), set()
        digits = list(idx)
        rng.shuffle(digits)
        attempts = 0
        n_seed = max(0, min(n_seed, N))
        while len(seed_cells) < n_seed and attempts < 300:
            attempts += 1
            i = rng.randint(1, N)
            j = rng.randint(1, N)
            b = ((i - 1) // BOX, (j - 1) // BOX)
            if i in used_rows or j in used_cols or b in used_boxes:
                continue
            k = digits[len(seed_cells) % N]
            seed_cells.append((i, j, k))
            used_rows.add(i)
            used_cols.add(j)
            used_boxes.add(b)
        for (i, j, k) in seed_cells:
            prob += x[i, j, k] == 1
        cells_str = ", ".join(f"x[{i},{j},{k}]=1" for i, j, k in seed_cells) or "(ไม่มี)"
        self.log(f"        -> เพิ่ม {len(seed_cells)} constraints: {cells_str}")
        if on_seed is not None:
            on_seed(list(seed_cells))

        # ---------------- Eq. (9) : row show-count bound -----------
        self.log("-" * 64)
        self.log(f"EQ.(9)  | จำนวนช่องที่แสดงต่อ 'แถว' อยู่ในช่วง [{n_min_row}, {n_max_row}]")
        for i in idx:
            s = pulp.lpSum(y[i, j] for j in idx)
            prob += s >= n_min_row
            prob += s <= n_max_row
        self.log(f"        -> เพิ่ม {2 * N} constraints")

        # ---------------- Eq. (10) : column show-count bound --------
        self.log(f"EQ.(10) | จำนวนช่องที่แสดงต่อ 'คอลัมน์' อยู่ในช่วง [{n_min_col}, {n_max_col}]")
        for j in idx:
            s = pulp.lpSum(y[i, j] for i in idx)
            prob += s >= n_min_col
            prob += s <= n_max_col
        self.log(f"        -> เพิ่ม {2 * N} constraints")

        # ---------------- Eq. (11) : sub-matrix show-count bound -----
        self.log(f"EQ.(11) | จำนวนช่องที่แสดงต่อ 'ตารางย่อย' อยู่ในช่วง [{n_min_box}, {n_max_box}]")
        for p in range(1, BOX + 1):
            for q in range(1, BOX + 1):
                i0 = (p - 1) * BOX + 1
                j0 = (q - 1) * BOX + 1
                s = pulp.lpSum(
                    y[i, j] for i in range(i0, i0 + BOX) for j in range(j0, j0 + BOX)
                )
                prob += s >= n_min_box
                prob += s <= n_max_box
        self.log(f"        -> เพิ่ม {2 * BOX * BOX} constraints")

        # ---------------- Eq. (13)-(15) : linearization -------------
        self.log("-" * 64)
        self.log("EQ.(13)-(15) | Linearize u_ijk = x_ijk * y_ij (ดูหมายเหตุด้านบนของไฟล์"
                  " เรื่องการแก้ไข Eq.13 จากความเท่ากับเป็นอสมการ)")
        for i in idx:
            for j in idx:
                for k in idx:
                    prob += u[i, j, k] >= x[i, j, k] + y[i, j] - 1  # (13, corrected)
                    prob += u[i, j, k] <= x[i, j, k]                # (14)
                    prob += u[i, j, k] <= y[i, j]                   # (15)
        self.log(f"        -> เพิ่ม {3 * N * N * N} constraints")

        # ---------------- Eq. (16) : count of each digit shown -------
        self.log(f"EQ.(16) | แต่ละเลข k ต้องถูกแสดงในโจทย์อยู่ในช่วง [{n_min_k}, {n_max_k}] ครั้ง")
        for k in idx:
            s = pulp.lpSum(u[i, j, k] for i in idx for j in idx)
            prob += s >= n_min_k
            prob += s <= n_max_k
        self.log(f"        -> เพิ่ม {2 * N} constraints")

        # ---------------- Eq. (17) : display variable -----------------
        self.log("EQ.(17) | กำหนด v_ij ให้เท่ากับเลขจริงในช่อง (i,j) : v_ij = Σ_k k·x_ijk")
        for i in idx:
            for j in idx:
                prob += v[i, j] == pulp.lpSum(k * x[i, j, k] for k in idx)
        self.log(f"        -> เพิ่ม {N * N} constraints")

        # ---------------- Eq. (18) : objective --------------------------
        self.log("-" * 64)
        self.log("EQ.(18) | ฟังก์ชันเป้าหมาย: minimize Σ y_ij  (จำนวนช่องที่แสดงน้อยที่สุด)")
        prob += pulp.lpSum(y[i, j] for i in idx for j in idx)

        # ---------------- Eq. (19)-(22) : domains ------------------------
        self.log("EQ.(19)-(22) | โดเมนของตัวแปร: x,y,u เป็น binary {0,1}, "
                  "v เป็นจำนวนเต็ม {0,...,9}  (กำหนดไว้แล้วตอนสร้างตัวแปร)")

        self.log("=" * 64)
        self.log(f"รวมทั้งหมด: {len(prob.variables())} ตัวแปร, "
                  f"{len(prob.constraints)} constraints")
        self.log(f"กำลังแก้ปัญหา MILP ด้วย CBC solver (time limit = {time_limit}s) ...")

        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
        t0 = time.time()
        prob.solve(solver)
        elapsed = time.time() - t0
        status_name = pulp.LpStatus[prob.status]
        self.log(f"สถานะ solver: {status_name}   (ใช้เวลา {elapsed:.2f} วินาที)")

        has_values = any(var.value() is not None for var in x.values())
        if status_name == "Infeasible" or not has_values:
            self.log("ไม่พบคำตอบที่เป็นไปได้ (infeasible) -- กรุณาลองผ่อนคลายขอบเขตพารามิเตอร์")
            return None

        solution = [[0] * N for _ in range(N)]
        shown = [[False] * N for _ in range(N)]
        for i in idx:
            for j in idx:
                for k in idx:
                    val = x[i, j, k].value()
                    if val is not None and val > 0.5:
                        solution[i - 1][j - 1] = k
                yv = y[i, j].value()
                shown[i - 1][j - 1] = bool(yv is not None and yv > 0.5)

        n_shown = sum(sum(1 for c in row if c) for row in shown)
        self.log(f"จำนวนช่องที่แสดงในโจทย์ (จากผลลัพธ์ MILP โดยตรง): {n_shown} ช่อง")

        return {
            "solution": solution,
            "shown": shown,
            "status": status_name,
            "elapsed": elapsed,
            "n_shown": n_shown,
        }


# ---------------------------------------------------------------------------
# ส่วนที่ 2: ตัวตรวจสอบ Unique Solution ด้วย Backtracking
#            (สอดคล้องกับแนวคิด "uniqueness condition check" ใน Algorithm 1
#             และ Algorithm 2 ของบทความ)
# ---------------------------------------------------------------------------
def _candidates(grid, i, j):
    used = set(grid[i]) | {grid[r][j] for r in range(N)}
    bi, bj = (i // BOX) * BOX, (j // BOX) * BOX
    used |= {grid[bi + di][bj + dj] for di in range(BOX) for dj in range(BOX)}
    used.discard(0)
    return [v for v in range(1, N + 1) if v not in used]


def _find_best_empty(grid):
    """เลือกช่องว่างที่มีจำนวนตัวเลือกน้อยที่สุดก่อน (MRV heuristic) เพื่อความเร็ว"""
    best, best_cands = None, None
    for i in range(N):
        for j in range(N):
            if grid[i][j] == 0:
                cands = _candidates(grid, i, j)
                if best is None or len(cands) < len(best_cands):
                    best, best_cands = (i, j), cands
                    if len(cands) <= 1:
                        return best, best_cands
    return best, best_cands


def count_solutions(grid, limit=2):
    """นับจำนวนคำตอบของ grid (0=ช่องว่าง) ด้วย backtracking search
    หยุดนับทันทีเมื่อถึง `limit` (ค่าเริ่มต้น = 2 พอสำหรับเช็ค uniqueness
    โดยไม่ต้องไล่หาคำตอบทั้งหมดซึ่งอาจมีจำนวนมหาศาล)
    """
    work = [row[:] for row in grid]
    counter = [0]

    def backtrack():
        if counter[0] >= limit:
            return
        pos, cands = _find_best_empty(work)
        if pos is None:
            counter[0] += 1
            return
        if not cands:
            return
        i, j = pos
        for val in cands:
            work[i][j] = val
            backtrack()
            work[i][j] = 0
            if counter[0] >= limit:
                return

    backtrack()
    return counter[0]


def ensure_unique(shown, solution, log=print, seed=None):
    """Fix-up แบบ backtracking: ถ้าโจทย์ที่ MILP สร้างมามีมากกว่า 1 คำตอบ
    ให้ทยอยเปิดเผยเบาะแสเพิ่มทีละช่อง (สุ่มตำแหน่ง) จนกว่าคำตอบจะ unique
    เทียบเท่าแนวคิด phase II ของ Algorithm 2 ในบทความ (การ re-store z
    เมื่อพบ t>1 แล้ววนซ้ำจนกระทั่ง t=1)

    คืนค่า: (shown_ใหม่, added_clues, puzzle_grid)
      โดย added_clues คือ list ของตำแหน่ง (i, j) แบบ 0-index เรียงตามลำดับ
      ที่ถูกเพิ่มเข้าไปจริง (ไว้ให้ GUI เล่นแอนิเมชันย้อนขั้นตอนจริงได้)
    """
    rng = random.Random(seed)
    shown = [row[:] for row in shown]
    puzzle = [
        [solution[i][j] if shown[i][j] else 0 for j in range(N)] for i in range(N)
    ]

    cnt = count_solutions(puzzle, limit=2)
    log(f"[Backtracking] ตรวจสอบคำตอบเบื้องต้น: พบ {cnt} คำตอบที่เป็นไปได้ (นับสูงสุด 2)")

    hidden = [(i, j) for i in range(N) for j in range(N) if not shown[i][j]]
    rng.shuffle(hidden)

    added_clues = []
    while cnt != 1 and hidden:
        i, j = hidden.pop()
        puzzle[i][j] = solution[i][j]
        shown[i][j] = True
        added_clues.append((i, j))
        cnt = count_solutions(puzzle, limit=2)
        log(f"  [t>1] เพิ่มเบาะแสที่ตำแหน่ง ({i + 1},{j + 1}) = {solution[i][j]} "
            f"-> ตรวจใหม่พบ {cnt} คำตอบ")

    if cnt == 1:
        log(f"[Backtracking] ✓ ยืนยัน UNIQUE SOLUTION แล้ว "
            f"(เพิ่มเบาะแสเสริมทั้งหมด {len(added_clues)} ช่อง)")
    else:
        log("[Backtracking] ✗ ไม่สามารถยืนยัน unique solution ได้ (กรณีนี้ผิดปกติมาก)")

    return shown, added_clues, puzzle


def grid_stats(shown_or_puzzle, is_shown_mask=True, solution=None):
    """สรุปจำนวนช่องที่แสดงต่อแถว/คอลัมน์/ตารางย่อย และจำนวนครั้งที่แต่ละเลขปรากฏ
    ใช้สำหรับ validate ผลลัพธ์แบบเดียวกับที่บทความทำใน Section 4 (model validation)
    """
    if is_shown_mask:
        mask = shown_or_puzzle
    else:
        mask = [[1 if v else 0 for v in row] for row in shown_or_puzzle]

    rows = [sum(mask[i]) for i in range(N)]
    cols = [sum(mask[i][j] for i in range(N)) for j in range(N)]
    boxes = []
    for p in range(0, N, BOX):
        for q in range(0, N, BOX):
            boxes.append(
                sum(mask[p + di][q + dj] for di in range(BOX) for dj in range(BOX))
            )

    digit_counts = None
    if solution is not None:
        digit_counts = {k: 0 for k in range(1, N + 1)}
        for i in range(N):
            for j in range(N):
                if mask[i][j]:
                    digit_counts[solution[i][j]] += 1

    return {"rows": rows, "cols": cols, "boxes": boxes, "digits": digit_counts}