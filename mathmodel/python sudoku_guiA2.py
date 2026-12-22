"""
Sudoku Generator + GUI (ไฟล์เดียว ไม่ต้องพึ่งไฟล์อื่น)
Algorithm 2 (Ates & Cavdur, 2025) - ไม่ใช้ ILP/solver

รัน:  python sudoku_gui_standalone.py

วิธีเล่น
  - เลือกระดับความยาก (ตามตารางที่ 2.1) แล้วกด "สร้างโจทย์ใหม่"
  - คลิกช่องว่าง แล้วกดเลข 1-9 เพื่อใส่ / Backspace หรือ Delete เพื่อลบ / ลูกศรเพื่อเลื่อน
  - "ตรวจคำตอบ" : ช่องที่ผิดเป็นสีแดง ช่องที่ถูกเป็นสีเขียว
  - "คำใบ้"      : เติมเลขที่ถูกต้องให้ 1 ช่อง
  - "เฉลย"       : แสดงคำตอบทั้งหมด
"""
import queue
import random
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

# ===========================================================================
# ส่วนที่ 1: อัลกอริทึม (Algorithm 2)
# ===========================================================================
N = 9
BOX = 3

# ตารางที่ 2.1 ระดับความยากของโจทย์ซูโดกุ  (ต่ำสุด, สูงสุด) ของจำนวนคำใบ้
# "ง่ายมาก" คือมากกว่า 46 ตัว -> กำหนดเพดานไว้ที่ 60 เพื่อไม่ให้ได้กระดานเกือบเต็ม
LEVELS = {
    "very_easy": (47, 60),
    "easy":      (36, 46),
    "medium":    (32, 35),
    "hard":      (28, 31),
    "very_hard": (17, 27),
}


# ---------------------------------------------------------------------------
# "x solves S" : ตรวจว่าใส่เลข k ที่ช่อง (i,j) แล้วไม่ขัดสมการ (1)-(3)
# ---------------------------------------------------------------------------
def solves_S(board, i, j, k):
    for t in range(N):
        if board[i][t] == k or board[t][j] == k:
            return False
    si, sj = BOX * (i // BOX), BOX * (j // BOX)
    for a in range(BOX):
        for b in range(BOX):
            if board[si + a][sj + b] == k:
                return False
    return True


# ---------------------------------------------------------------------------
# Phase I: สร้างกระดานเต็ม (สุ่ม k ทีละช่อง + ตรวจ S + ย้อนกลับเมื่อตัน)
# ---------------------------------------------------------------------------
def phase1_construct(rng):
    x = [[0] * N for _ in range(N)]

    def fill(pos):
        if pos == N * N:
            return True
        i, j = divmod(pos, N)
        ks = list(range(1, N + 1))
        rng.shuffle(ks)                      # generate k แบบสุ่ม
        for k in ks:
            if solves_S(x, i, j, k):         # if x solves S
                x[i][j] = k                  # x_ijk = 1
                if fill(pos + 1):
                    return True
                x[i][j] = 0                  # ตัน -> ถอยกลับ
        return False

    fill(0)
    return x


# ---------------------------------------------------------------------------
# ตรวจ uniqueness : นับจำนวนคำตอบ t (หยุดทันทีเมื่อ t > 1)
# ---------------------------------------------------------------------------
def count_solutions(board, limit=2):
    best = None
    for i in range(N):
        for j in range(N):
            if board[i][j] == 0:
                cand = [k for k in range(1, N + 1) if solves_S(board, i, j, k)]
                if not cand:
                    return 0
                if best is None or len(cand) < len(best[2]):
                    best = (i, j, cand)
    if best is None:
        return 1
    i, j, cand = best
    t = 0
    for k in cand:
        board[i][j] = k
        t += count_solutions(board, limit - t)
        board[i][j] = 0
        if t >= limit:
            break
    return t


# ---------------------------------------------------------------------------
# Phase II: สร้างโจทย์ (เจาะช่อง)
# ---------------------------------------------------------------------------
def phase2_create(x, target, rng):
    z = [[1] * N for _ in range(N)]          # z_ij = 1 : แสดงเป็นคำใบ้
    clues = N * N
    cells = [(i, j) for i in range(N) for j in range(N)]
    rng.shuffle(cells)                       # generate i,j แบบสุ่ม

    for i, j in cells:                       # stopping criteria: ถึงเป้า หรือครบทุกช่อง
        if clues <= target:
            break
        z[i][j] = 0
        temp = [[x[a][b] if z[a][b] else 0 for b in range(N)] for a in range(N)]
        t = count_solutions(temp, limit=2)
        if t > 1:
            z[i][j] = 1                      # alternative solutions exist -> re-store z
        else:
            clues -= 1                       # t = 1 -> unique -> update y
    puzzle = [[x[a][b] if z[a][b] else 0 for b in range(N)] for a in range(N)]
    return puzzle, clues


def generate(level="medium", seed=None, max_tries=50):
    lo, hi = LEVELS[level]
    rng = random.Random(seed)
    x = phase1_construct(rng)                # Phase I
    target = rng.randint(lo, hi)
    for _ in range(max_tries):               # Phase II (สุ่มลำดับเจาะใหม่ถ้าไม่ถึงช่วง)
        puzzle, clues = phase2_create(x, target, rng)
        if lo <= clues <= hi:
            return puzzle, x, clues
    raise RuntimeError("สร้างโจทย์ในช่วงที่ต้องการไม่สำเร็จ ลองเปลี่ยน seed")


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


# ===========================================================================
# ส่วนที่ 2: GUI
# ===========================================================================
CELL = 56
PAD = 16
SIZE = CELL * N + PAD * 2

LEVEL_TH = {
    "very_easy": "ง่ายมาก",
    "easy": "ง่าย",
    "medium": "ปานกลาง",
    "hard": "ยาก",
    "very_hard": "ยากมาก",
}
TH_TO_KEY = {v: k for k, v in LEVEL_TH.items()}

C_BG = "#f5f6fa"
C_GRID = "#2f3640"
C_SEL = "#cfe3ff"
C_SAME = "#e6efff"
C_GIVEN = "#1e272e"
C_USER = "#0066cc"
C_OK = "#c8f7c5"
C_BAD = "#ffc9c9"
C_HINT = "#fff3b0"


class SudokuApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sudoku Generator - Algorithm 2 (Ates & Cavdur, 2025)")
        self.configure(bg=C_BG)
        self.resizable(False, False)

        self.puzzle = [[0] * N for _ in range(N)]
        self.solution = [[0] * N for _ in range(N)]
        self.user = [[0] * N for _ in range(N)]       # เลขที่ผู้เล่นใส่
        self.mark = {}                                 # (r,c) -> สีพื้น (ผล check / hint)
        self.sel = None
        self.busy = False
        self.t_start = None

        self._build_ui()
        self.bind("<Key>", self.on_key)
        self.generate()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        top = tk.Frame(self, bg=C_BG)
        top.pack(padx=PAD, pady=(PAD, 4), fill="x")

        tk.Label(top, text="ระดับ:", bg=C_BG).pack(side="left")
        self.level_var = tk.StringVar(value=LEVEL_TH["medium"])
        self.level_box = ttk.Combobox(
            top, textvariable=self.level_var, state="readonly", width=10,
            values=[LEVEL_TH[k] for k in LEVELS])
        self.level_box.pack(side="left", padx=(4, 12))

        tk.Label(top, text="Seed:", bg=C_BG).pack(side="left")
        self.seed_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.seed_var, width=8).pack(side="left", padx=(4, 12))

        self.gen_btn = ttk.Button(top, text="สร้างโจทย์ใหม่", command=self.generate)
        self.gen_btn.pack(side="left")

        self.info_var = tk.StringVar()
        tk.Label(self, textvariable=self.info_var, bg=C_BG, fg="#555").pack()

        self.canvas = tk.Canvas(self, width=SIZE, height=SIZE, bg="white",
                                highlightthickness=0)
        self.canvas.pack(padx=PAD, pady=4)
        self.canvas.bind("<Button-1>", self.on_click)

        bar = tk.Frame(self, bg=C_BG)
        bar.pack(padx=PAD, pady=(4, 4))
        ttk.Button(bar, text="ตรวจคำตอบ", command=self.check).pack(side="left", padx=3)
        ttk.Button(bar, text="คำใบ้", command=self.hint).pack(side="left", padx=3)
        ttk.Button(bar, text="เฉลย", command=self.show_solution).pack(side="left", padx=3)
        ttk.Button(bar, text="ล้างที่ใส่", command=self.clear_user).pack(side="left", padx=3)

        self.status_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.status_var, bg=C_BG, fg="#333",
                 font=("TkDefaultFont", 10, "bold")).pack(pady=(0, PAD))

    # ------------------------------------------------------------ generate
    def generate(self):
        if self.busy:
            return
        key = TH_TO_KEY[self.level_var.get()]
        s = self.seed_var.get().strip()
        try:
            seed = int(s) if s else None
        except ValueError:
            messagebox.showwarning("Seed ไม่ถูกต้อง", "Seed ต้องเป็นจำนวนเต็ม")
            return

        self.busy = True
        self.gen_btn.state(["disabled"])
        self.status_var.set("กำลังสร้างโจทย์ ...")

        q = queue.Queue()

        def work():                          # รันใน thread แยก ห้ามเรียก Tk จากที่นี่
            t0 = time.perf_counter()
            try:
                puzzle, solution, clues = generate(key, seed)
                err = None
            except Exception as e:           # noqa: BLE001
                puzzle = solution = clues = None
                err = str(e)
            q.put((key, puzzle, solution, clues, time.perf_counter() - t0, err))

        def poll():                          # รันใน main thread
            try:
                self._done(*q.get_nowait())
            except queue.Empty:
                self.after(50, poll)

        threading.Thread(target=work, daemon=True).start()
        self.after(50, poll)

    def _done(self, key, puzzle, solution, clues, dt, err):
        self.busy = False
        self.gen_btn.state(["!disabled"])
        if err:
            self.status_var.set("")
            messagebox.showerror("สร้างโจทย์ไม่สำเร็จ", err)
            return
        self.puzzle, self.solution = puzzle, solution
        self.user = [[0] * N for _ in range(N)]
        self.mark = {}
        self.sel = None
        lo, hi = LEVELS[key]
        self.info_var.set(
            f"ระดับ{LEVEL_TH[key]} (ช่วงคำใบ้ {lo}-{hi})  |  คำใบ้ {clues} ตัว  |  สร้างใน {dt:.3f} วินาที")
        self.status_var.set("")
        self.redraw()

    # -------------------------------------------------------------- events
    def on_click(self, ev):
        c = (ev.x - PAD) // CELL
        r = (ev.y - PAD) // CELL
        if 0 <= r < N and 0 <= c < N:
            self.sel = (r, c)
            self.redraw()

    def on_key(self, ev):
        if self.sel is None:
            return
        r, c = self.sel
        k = ev.keysym
        moves = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
        if k in moves:
            dr, dc = moves[k]
            self.sel = ((r + dr) % N, (c + dc) % N)
            self.redraw()
            return
        if self.puzzle[r][c]:
            return                                   # ช่องคำใบ้แก้ไม่ได้
        if ev.char in "123456789" and ev.char:
            self.user[r][c] = int(ev.char)
            self.mark.pop((r, c), None)
        elif k in ("BackSpace", "Delete", "0"):
            self.user[r][c] = 0
            self.mark.pop((r, c), None)
        else:
            return
        self.redraw()
        self._check_finished()

    # ------------------------------------------------------------- actions
    def check(self):
        self.mark = {}
        wrong = empty = 0
        for r in range(N):
            for c in range(N):
                if self.puzzle[r][c]:
                    continue
                v = self.user[r][c]
                if v == 0:
                    empty += 1
                elif v == self.solution[r][c]:
                    self.mark[(r, c)] = C_OK
                else:
                    self.mark[(r, c)] = C_BAD
                    wrong += 1
        self.status_var.set(f"ผิด {wrong} ช่อง | ยังว่าง {empty} ช่อง")
        self.redraw()

    def hint(self):
        cells = [(r, c) for r in range(N) for c in range(N)
                 if not self.puzzle[r][c] and self.user[r][c] != self.solution[r][c]]
        if not cells:
            return
        r, c = self.sel if self.sel in cells else cells[0]
        self.user[r][c] = self.solution[r][c]
        self.mark[(r, c)] = C_HINT
        self.sel = (r, c)
        self.redraw()
        self._check_finished()

    def show_solution(self):
        for r in range(N):
            for c in range(N):
                if not self.puzzle[r][c]:
                    self.user[r][c] = self.solution[r][c]
        self.mark = {}
        self.status_var.set("แสดงเฉลยแล้ว")
        self.redraw()

    def clear_user(self):
        self.user = [[0] * N for _ in range(N)]
        self.mark = {}
        self.status_var.set("")
        self.redraw()

    def _check_finished(self):
        for r in range(N):
            for c in range(N):
                if (self.puzzle[r][c] or self.user[r][c]) != self.solution[r][c]:
                    return
        self.status_var.set("ถูกต้องทั้งหมด! 🎉")

    # ------------------------------------------------------------- drawing
    def redraw(self):
        cv = self.canvas
        cv.delete("all")
        sel_val = None
        if self.sel:
            sr, sc = self.sel
            sel_val = self.puzzle[sr][sc] or self.user[sr][sc] or None

        for r in range(N):
            for c in range(N):
                x0, y0 = PAD + c * CELL, PAD + r * CELL
                fill = "white"
                v = self.puzzle[r][c] or self.user[r][c]
                if self.sel:
                    sr, sc = self.sel
                    if (r, c) == (sr, sc):
                        fill = C_SEL
                    elif sel_val and v == sel_val:
                        fill = C_SAME
                if (r, c) in self.mark:
                    fill = self.mark[(r, c)]
                cv.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill=fill,
                                    outline="#b2bec3")
                if v:
                    given = bool(self.puzzle[r][c])
                    cv.create_text(x0 + CELL / 2, y0 + CELL / 2, text=str(v),
                                   font=("TkDefaultFont", 22, "bold" if given else "normal"),
                                   fill=C_GIVEN if given else C_USER)

        for i in range(N + 1):                       # เส้นตาราง (หนาทุก 3 ช่อง)
            w = 3 if i % BOX == 0 else 1
            col = C_GRID if i % BOX == 0 else "#b2bec3"
            p = PAD + i * CELL
            cv.create_line(PAD, p, PAD + N * CELL, p, width=w, fill=col)
            cv.create_line(p, PAD, p, PAD + N * CELL, width=w, fill=col)


if __name__ == "__main__":
    SudokuApp().mainloop()