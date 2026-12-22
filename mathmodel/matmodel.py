import math
import random
import time
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pulp


# =====================================================================
#  MILP model (Ates & Cavdur, 2025)  -- เหมือนโค้ดเดิม
# =====================================================================
class SudokuPaperMILP:
    PRESETS = {"Easy": (4, 6), "Medium": (3, 5), "Hard": (2, 4)}

    def __init__(self, size=9, difficulty="Medium", update_callback=None,
                 status_callback=None, g_callback=None, time_limit=300, randomize=True):
        self.size = size
        self.sub_size = int(math.sqrt(size))
        self.grid = np.zeros((size, size), dtype=int)
        self.mask = np.zeros((size, size), dtype=int)
        self.G = []
        self.update_callback = update_callback
        self.status_callback = status_callback
        self.g_callback = g_callback
        self.time_limit = time_limit
        self.randomize = randomize

        lo, hi = self.PRESETS.get(difficulty, (3, 5))
        scale = size / 9.0
        lo, hi = max(1, round(lo * scale)), max(1, round(hi * scale))
        self.n_C_min = self.n_R_min = self.n_S_min = self.n_K_min = lo
        self.n_C_max = self.n_R_max = self.n_S_max = self.n_K_max = hi

    def _status(self, msg):
        if self.status_callback:
            self.status_callback(msg)

    def random_set_G(self):
        g_grid = np.zeros((self.size, self.size), dtype=int)
        self.G = []
        s = self.sub_size
        for b in range(s):
            nums = list(range(1, self.size + 1))
            random.shuffle(nums)
            idx = 0
            for i in range(s):
                for j in range(s):
                    r, c = b * s + i, b * s + j
                    g_grid[r][c] = nums[idx]
                    self.G.append((r, c, nums[idx]))
                    idx += 1
        return g_grid

    def generate(self):
        n, s = self.size, self.sub_size
        R = range(n)
        K = range(1, n + 1)
        prob = pulp.LpProblem("Sudoku_Puzzle_Generation_Ates_Cavdur", pulp.LpMinimize)

        self._status("MILP: Initializing variables x, y, u, v ...")
        x = pulp.LpVariable.dicts("x", (R, R, K), 0, 1, pulp.LpBinary)
        y = pulp.LpVariable.dicts("y", (R, R), 0, 1, pulp.LpBinary)
        u = pulp.LpVariable.dicts("u", (R, R, K), 0, 1, pulp.LpBinary)
        v = pulp.LpVariable.dicts("v", (R, R), 0, n, pulp.LpInteger)

        obj = pulp.lpSum(y[i][j] for i in R for j in R)
        if self.randomize:
            obj += pulp.lpSum(1e-4 * random.random() * x[i][j][k] for i in R for j in R for k in K)
        prob += obj

        self._status("MILP: Eq (1) rows ...")
        for i in R:
            for k in K:
                prob += pulp.lpSum(x[i][j][k] for j in R) == 1
        self._status("MILP: Eq (2) columns ...")
        for j in R:
            for k in K:
                prob += pulp.lpSum(x[i][j][k] for i in R) == 1
        self._status("MILP: Eq (3) sub-matrices ...")
        for p in range(s):
            for q in range(s):
                for k in K:
                    prob += pulp.lpSum(x[p * s + a][q * s + b][k]
                                       for a in range(s) for b in range(s)) == 1
        self._status("MILP: Eq (4) cells ...")
        for i in R:
            for j in R:
                prob += pulp.lpSum(x[i][j][k] for k in K) == 1

        self._status("MILP: Random set G, Eq (5) ...")
        g_grid = self.random_set_G()
        if self.g_callback:
            self.g_callback(g_grid.copy())
            time.sleep(1.5)
        for (i, j, k) in self.G:
            prob += x[i][j][k] == 1

        self._status("MILP: Eq (9)-(11) shown cells per row / column / sub-matrix ...")
        for i in R:
            prob += pulp.lpSum(y[i][j] for j in R) >= self.n_C_min
            prob += pulp.lpSum(y[i][j] for j in R) <= self.n_C_max
        for j in R:
            prob += pulp.lpSum(y[i][j] for i in R) >= self.n_R_min
            prob += pulp.lpSum(y[i][j] for i in R) <= self.n_R_max
        for p in range(s):
            for q in range(s):
                box = pulp.lpSum(y[p * s + a][q * s + b] for a in range(s) for b in range(s))
                prob += box >= self.n_S_min
                prob += box <= self.n_S_max

        self._status("MILP: Eq (13)-(16) linearisation of x*y ...")
        for i in R:
            for j in R:
                for k in K:
                    prob += u[i][j][k] >= x[i][j][k] + y[i][j] - 1
                    prob += u[i][j][k] <= x[i][j][k]
                    prob += u[i][j][k] <= y[i][j]
        for k in K:
            tot = pulp.lpSum(u[i][j][k] for i in R for j in R)
            prob += tot >= self.n_K_min
            prob += tot <= self.n_K_max

        self._status("MILP: Eq (17) v = sum k*x ...")
        for i in R:
            for j in R:
                prob += v[i][j] == pulp.lpSum(k * x[i][j][k] for k in K)

        self._status("MILP: Solver running ...")
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=self.time_limit))

        try:
            for i in R:
                for j in R:
                    self.grid[i][j] = int(round(pulp.value(v[i][j])))
                    self.mask[i][j] = int(round(pulp.value(y[i][j])))
        except TypeError:
            self._status("MILP: Failed to find solution.")
            return False

        if not self._valid():
            self._status("MILP: Failed to find solution.")
            return False

        self._status(f"MILP: {pulp.LpStatus[prob.status]} - {int(self.mask.sum())} clues.")
        if self.update_callback:
            self.update_callback(self.grid.copy())
        return True

    def _valid(self):
        n, s = self.size, self.sub_size
        full = set(range(1, n + 1))
        g = self.grid
        for i in range(n):
            if set(g[i, :]) != full or set(g[:, i]) != full:
                return False
        for p in range(s):
            for q in range(s):
                if set(g[p * s:(p + 1) * s, q * s:(q + 1) * s].flatten()) != full:
                    return False
        return all(g[i][j] == k for (i, j, k) in self.G)

    @property
    def puzzle_grid(self):
        return self.grid * self.mask


# =====================================================================
#  GUI
# =====================================================================
CELL = 56
PAD = 20


class SudokuGUI:
    def __init__(self, root):
        self.root = root
        root.title("Sudoku Generator - MILP (Ates & Cavdur, 2025)")
        root.resizable(False, False)

        self.q = queue.Queue()
        self.model = None
        self.n = 9
        self.solution = None          # full grid
        self.mask = None              # given cells
        self.user = None              # user-entered values
        self.preview = None           # grid shown during generation (G / full)
        self.preview_kind = None      # "G" or "full"
        self.sel = None
        self.check_result = {}        # (r,c) -> True/False
        self.show_solution = False
        self.busy = False

        self._build_widgets()
        self._draw()
        self.root.after(100, self._poll)

    # ---------- widgets ----------
    def _build_widgets(self):
        top = ttk.Frame(self.root, padding=8)
        top.grid(row=0, column=0, sticky="ew")

        ttk.Label(top, text="Size:").pack(side="left")
        self.size_var = tk.StringVar(value="9")
        ttk.Combobox(top, textvariable=self.size_var, values=["4", "9"],
                     width=3, state="readonly").pack(side="left", padx=(2, 10))

        ttk.Label(top, text="Difficulty:").pack(side="left")
        self.diff_var = tk.StringVar(value="Medium")
        ttk.Combobox(top, textvariable=self.diff_var, values=["Easy", "Medium", "Hard"],
                     width=8, state="readonly").pack(side="left", padx=(2, 10))

        ttk.Label(top, text="Time limit (s):").pack(side="left")
        self.tl_var = tk.IntVar(value=120)
        ttk.Spinbox(top, from_=5, to=600, textvariable=self.tl_var,
                    width=5).pack(side="left", padx=(2, 10))

        self.gen_btn = ttk.Button(top, text="Generate", command=self.on_generate)
        self.gen_btn.pack(side="left", padx=4)

        side = ttk.Frame(self.root, padding=(8, 0))
        side.grid(row=2, column=0, sticky="ew")
        self.check_btn = ttk.Button(side, text="Check", command=self.on_check, state="disabled")
        self.check_btn.pack(side="left", padx=2)
        self.hint_btn = ttk.Button(side, text="Hint", command=self.on_hint, state="disabled")
        self.hint_btn.pack(side="left", padx=2)
        self.clear_btn = ttk.Button(side, text="Clear mine", command=self.on_clear, state="disabled")
        self.clear_btn.pack(side="left", padx=2)
        self.solve_btn = ttk.Button(side, text="Show solution", command=self.on_solve, state="disabled")
        self.solve_btn.pack(side="left", padx=2)

        size_px = PAD * 2 + CELL * 9
        self.canvas = tk.Canvas(self.root, width=size_px, height=size_px,
                                bg="white", highlightthickness=0)
        self.canvas.grid(row=1, column=0, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Key>", self.on_key)

        self.progress = ttk.Progressbar(self.root, mode="indeterminate", length=size_px - 16)
        self.progress.grid(row=3, column=0, padx=8, pady=(6, 0))
        self.status = tk.StringVar(value="กด Generate เพื่อสร้างปริศนา")
        ttk.Label(self.root, textvariable=self.status, anchor="w",
                  wraplength=size_px - 16).grid(row=4, column=0, sticky="ew", padx=8, pady=6)

    # ---------- drawing ----------
    def _cell_size(self):
        return (CELL * 9) / self.n

    def _draw(self):
        c = self.canvas
        c.delete("all")
        n = self.n
        cs = self._cell_size()
        s = int(math.sqrt(n))
        x0 = y0 = PAD

        # cell backgrounds
        for r in range(n):
            for col in range(n):
                fill = "white"
                if self.sel == (r, col):
                    fill = "#fff3b0"
                elif self.sel and (self.sel[0] == r or self.sel[1] == col):
                    fill = "#f2f6fc"
                if (r, col) in self.check_result and not self.show_solution:
                    fill = "#b9f6ca" if self.check_result[(r, col)] else "#ff8a80"
                c.create_rectangle(x0 + col * cs, y0 + r * cs,
                                   x0 + (col + 1) * cs, y0 + (r + 1) * cs,
                                   fill=fill, outline="#c8c8c8")

        # numbers
        fsize = int(cs * 0.5)
        for r in range(n):
            for col in range(n):
                cx, cy = x0 + (col + .5) * cs, y0 + (r + .5) * cs
                txt, colr, weight = None, "black", "normal"

                if self.preview is not None:
                    v = self.preview[r][col]
                    if v:
                        txt = str(v)
                        colr = "#e65100" if self.preview_kind == "G" else "#1565c0"
                        weight = "bold"
                elif self.solution is not None:
                    if self.mask[r][col]:
                        txt, colr, weight = str(self.solution[r][col]), "black", "bold"
                    elif self.show_solution:
                        txt, colr = str(self.solution[r][col]), "#1565c0"
                    elif self.user[r][col]:
                        txt, colr = str(self.user[r][col]), "#2e7d32"
                if txt:
                    c.create_text(cx, cy, text=txt, fill=colr,
                                  font=("Helvetica", fsize, weight))

        # thick lines for sub-boxes
        for i in range(s + 1):
            w = 3
            c.create_line(x0 + i * s * cs, y0, x0 + i * s * cs, y0 + n * cs, width=w)
            c.create_line(x0, y0 + i * s * cs, x0 + n * cs, y0 + i * s * cs, width=w)

    # ---------- generate ----------
    def on_generate(self):
        if self.busy:
            return
        self.busy = True
        self.n = int(self.size_var.get())
        self.solution = self.mask = self.user = None
        self.preview = None
        self.sel = None
        self.check_result = {}
        self.show_solution = False
        self.solve_btn.config(text="Show solution")
        self._set_play_buttons(False)
        self.gen_btn.config(state="disabled")
        self.progress.start(12)
        self._draw()

        n, diff, tl = self.n, self.diff_var.get(), self.tl_var.get()

        def work():
            m = SudokuPaperMILP(
                n, diff,
                status_callback=lambda msg: self.q.put(("status", msg)),
                g_callback=lambda g: self.q.put(("G", g)),
                update_callback=lambda g: self.q.put(("full", g)),
                time_limit=tl,
            )
            t = time.time()
            try:
                ok = m.generate()
            except Exception as e:  # e.g. solver not found
                self.q.put(("error", str(e)))
                return
            self.q.put(("done", (ok, m, time.time() - t)))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "status":
                    self.status.set(data)
                elif kind in ("G", "full"):
                    self.preview, self.preview_kind = data, kind
                    self._draw()
                elif kind == "error":
                    self._finish()
                    self.preview = None
                    self._draw()
                    messagebox.showerror("Error", data)
                elif kind == "done":
                    ok, m, secs = data
                    self._finish()
                    self.preview = None
                    if ok:
                        self.model = m
                        self.solution = m.grid.copy()
                        self.mask = m.mask.copy()
                        self.user = np.zeros_like(self.solution)
                        self.status.set(f"สร้างเสร็จใน {secs:.1f}s | clues = {int(m.mask.sum())} "
                                        f"| คลิกช่องว่างแล้วพิมพ์ตัวเลข")
                        self._set_play_buttons(True)
                    else:
                        self.status.set("สร้างไม่สำเร็จ (infeasible / หมดเวลา) ลองเพิ่ม time limit")
                    self._draw()
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self):
        self.busy = False
        self.progress.stop()
        self.gen_btn.config(state="normal")

    def _set_play_buttons(self, on):
        st = "normal" if on else "disabled"
        for b in (self.check_btn, self.hint_btn, self.clear_btn, self.solve_btn):
            b.config(state=st)

    # ---------- play ----------
    def on_click(self, ev):
        if self.solution is None:
            return
        cs = self._cell_size()
        col = int((ev.x - PAD) // cs)
        r = int((ev.y - PAD) // cs)
        if 0 <= r < self.n and 0 <= col < self.n:
            self.sel = (r, col)
            self.check_result = {}
            self._draw()

    def on_key(self, ev):
        if self.solution is None or self.sel is None or self.show_solution:
            return
        r, c = self.sel
        if self.mask[r][c]:
            return
        if ev.char and ev.char.isdigit() and 1 <= int(ev.char) <= self.n:
            self.user[r][c] = int(ev.char)
        elif ev.keysym in ("BackSpace", "Delete", "0"):
            self.user[r][c] = 0
        else:
            return
        self.check_result = {}
        self._draw()
        if self._is_complete():
            messagebox.showinfo("Sudoku", "ถูกต้องทั้งหมด! 🎉")

    def _is_complete(self):
        filled = np.where(self.mask == 1, self.solution, self.user)
        return bool((filled == self.solution).all())

    def on_check(self):
        self.check_result = {}
        for r in range(self.n):
            for c in range(self.n):
                if not self.mask[r][c] and self.user[r][c]:
                    self.check_result[(r, c)] = bool(self.user[r][c] == self.solution[r][c])
        self._draw()

    def on_hint(self):
        empties = [(r, c) for r in range(self.n) for c in range(self.n)
                   if not self.mask[r][c] and self.user[r][c] != self.solution[r][c]]
        if not empties:
            return
        r, c = self.sel if self.sel in empties else random.choice(empties)
        self.user[r][c] = self.solution[r][c]
        self.sel = (r, c)
        self.check_result = {}
        self._draw()

    def on_clear(self):
        self.user[:] = 0
        self.check_result = {}
        self._draw()

    def on_solve(self):
        self.show_solution = not self.show_solution
        self.solve_btn.config(text="Hide solution" if self.show_solution else "Show solution")
        self._draw()


if __name__ == "__main__":
    root = tk.Tk()
    SudokuGUI(root)
    root.mainloop()