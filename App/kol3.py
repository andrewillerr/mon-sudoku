# This program by CPE66-001 Of KASETSART UNIVERSITY SAKONNAKHON PROVINCE CAMPUS
# Generating Sudoku Puzzles via Linear Programming and Optimizing Special Rules Placement Using a Genetic Algorithm

import random
import math
import time
from collections import Counter
import numpy as np
import tkinter as tk
from tkinter import messagebox, ttk, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from deap import base, creator, tools
import sys
import threading
import queue
import pandas as pd
import pulp
import pymongo
import hashlib

# เพิ่มขีดจำกัด Recursion
sys.setrecursionlimit(20000)

# ==============================================================================
# 1. CONFIGURATION GLOBAL
# ==============================================================================
class GameConfig:
    SIZE = 9
    SUB_SIZE = 3
    CURRENT_FIXED = None
    
    # --- SOLVER PARAMS ---
    GA_POP_SIZE = 600
    GA_GENS = 1000
    GA_CROSSOVER_PROB = 0.8
    GA_MUTATION_PROB = 0.1
    GA_TOURNAMENT_SIZE = 3
    GA_ELITE_COUNT = 5
    GA_MAX_TIME_SEC = 300
    
    EXACT_MAX_TIME_SEC = 300

    # --- DESIGNER PARAMS ---
    DESIGN_ALGO = "GA"              # "GA" / "PSO" / "GA+PSO" (เลือกตอนเข้า Phase IV)
    DESIGN_POP_SIZE = 500
    DESIGN_GENS = 1000
    DESIGN_CROSSOVER_RATE = 0.8
    DESIGN_MUTATION_RATE = 0.3      # ความน่าจะเป็นที่ "ทั้งตัว" จะถูก mutate
    DESIGN_MAINTAIN = 0.05          # Elitism rate
    TOURNAMENT_SIZE = 3
    DESIGN_MAX_DURATION = float('inf')

    # --- PSO / HYBRID PARAMS ---
    PSO_SWARM_SIZE = 100
    PSO_ITERS = 500
    PSO_W_MAX = 0.9          # inertia เริ่มต้น (ลดลงเชิงเส้นไป PSO_W_MIN)
    PSO_W_MIN = 0.4
    PSO_C1 = 1.5             # cognitive
    PSO_C2 = 1.5             # social
    PSO_VMAX_RATIO = 0.5     # Vmax = ratio * (size-1)
    HYBRID_STALL_GENS = 30   # GA ไม่พัฒนากี่รุ่น แล้วส่งต่อให้ PSO

    # --- MOO WEIGHTS (F(x) = w1*S(x) + w2*B(x) + w3*P(x)) ---
    WEIGHT_SYMMETRY = 0.3
    WEIGHT_BALANCE = 0.2
    WEIGHT_SPACE = 0.5

# ==============================================================================
# 2. GENERATORS (MILP & BACKTRACKING)
# ==============================================================================

class SudokuMILPGeneratorPhase1:
    """
    Phase 1: Generates a valid full Sudoku grid using Mathematical Programming (MILP).
    """
    def __init__(self, size, update_callback=None, status_callback=None):
        self.size = size
        self.sub_size = int(math.sqrt(size))
        self.grid = np.zeros((size, size), dtype=int)
        self.update_callback = update_callback
        self.status_callback = status_callback 

    def generate(self):
        if self.status_callback: self.status_callback("MILP: Initializing Variables...")
        
        prob = pulp.LpProblem("Sudoku_Full_Grid_Gen_Phase1", pulp.LpMaximize)
        
        rows = range(self.size)
        cols = range(self.size)
        vals = range(1, self.size + 1)
        
        x = pulp.LpVariable.dicts("x", (rows, cols, vals), 0, 1, pulp.LpInteger)

        if self.status_callback: self.status_callback("MILP: Applying Cell Constraints...")
        for r in rows:
            for c in cols:
                prob += pulp.lpSum([x[r][c][v] for v in vals]) == 1

        if self.status_callback: self.status_callback("MILP: Applying Row Constraints...")
        for r in rows:
            for v in vals:
                prob += pulp.lpSum([x[r][c][v] for c in cols]) == 1

        if self.status_callback: self.status_callback("MILP: Applying Column Constraints...")
        for c in cols:
            for v in vals:
                prob += pulp.lpSum([x[r][c][v] for r in rows]) == 1

        if self.status_callback: self.status_callback("MILP: Applying Sub-grid Constraints...")
        for r_box in range(0, self.size, self.sub_size):
            for c_box in range(0, self.size, self.sub_size):
                for v in vals:
                    box_vars = [
                        x[r_box + i][c_box + j][v]
                        for i in range(self.sub_size)
                        for j in range(self.sub_size)
                    ]
                    prob += pulp.lpSum(box_vars) == 1

        if self.status_callback: self.status_callback("MILP: Randomizing Objective Function...")
        prob += pulp.lpSum([random.random() * x[r][c][v] for r in rows for c in cols for v in vals])

        if self.status_callback: self.status_callback("MILP: Solver Running...")
        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] == 'Optimal':
            if self.status_callback: self.status_callback("MILP: Optimal Solution Found.")
            for r in rows:
                for c in cols:
                    for v in vals:
                        if pulp.value(x[r][c][v]) == 1:
                            self.grid[r][c] = v
                            
            if self.update_callback:
                self.update_callback(self.grid.copy())
                
            return True
        else:
            if self.status_callback: self.status_callback("MILP: Failed to find solution.")
            return False

class SudokuPaperMILP:
    """
    Combined MILP of Ates & Cavdur (2025): Eq (1)-(5) and (9)-(22). Eq (6)-(8) (Sudoku variants) are omitted.
    One model returns BOTH the full grid (x / v) and the puzzle mask (y).
        x[i][j][k] = 1 if cell (i,j) holds k      (19)
        y[i][j]    = 1 if cell (i,j) is shown      (20)
        u[i][j][k] = x[i][j][k] * y[i][j]          (21)  linearised by (13)-(15)
        v[i][j]    = value of cell (i,j)           (22)  defined by (17)
    GUI hooks:
        step_callback(key, state)   state in {"running", "done", "failed"}
        hl_callback(kind, idx)      kind in {"row","col","box","all","cells","none"}
    """
    PRESETS = {"Easy": (4, 6), "Medium": (3, 5), "Hard": (2, 4)}   # (n_min, n_max) per row/col/box for 9x9

    # (key, label) in the order they are executed -> used by the GUI step panel
    STEPS = [
        ("vars",   "Variables x, y, u, v        (19)-(22)"),
        ("eq4",    "(4)  one value per cell"),
        ("eq1",    "(1)  each digit once per ROW"),
        ("eq2",    "(2)  each digit once per COLUMN"),
        ("eq3",    "(3)  each digit once per SUB-MATRIX"),
        ("eq5",    "(5)  Set G: random given cells"),
        ("eq9_11", "(9)-(11)  clues per row/col/box"),
        ("eq13_16", "(13)-(16)  u = x*y, digit counts"),
        ("eq17",   "(17) v = sum k*x"),
        ("eq18",   "(18) objective: min sum y"),
        ("solve",  "Solve (CBC)"),
        ("read",   "Read x, y, v"),
    ]

    def __init__(self, size=9, difficulty="Medium", update_callback=None, status_callback=None,
                 g_callback=None, step_callback=None, hl_callback=None, delay_getter=None,
                 time_limit=300, randomize=True):
        self.size = size
        self.sub_size = int(math.sqrt(size))
        self.grid = np.zeros((size, size), dtype=int)   # full solution (v)
        self.mask = np.zeros((size, size), dtype=int)   # y
        self.G = []                                      # [(i, j, k)]  Eq (5)
        self.update_callback = update_callback
        self.status_callback = status_callback
        self.g_callback = g_callback
        self.step_callback = step_callback
        self.hl_callback = hl_callback
        self.delay_getter = delay_getter
        self.time_limit = time_limit
        self.randomize = randomize

        lo, hi = self.PRESETS.get(difficulty, (3, 5))
        scale = size / 9.0
        lo, hi = max(1, round(lo * scale)), max(1, round(hi * scale))
        self.n_C_min = self.n_R_min = self.n_S_min = self.n_K_min = lo
        self.n_C_max = self.n_R_max = self.n_S_max = self.n_K_max = hi

    # ---- GUI helpers -------------------------------------------------------------------
    def _status(self, msg):
        if self.status_callback:
            self.status_callback(msg)

    def _step(self, key, state):
        if self.step_callback:
            self.step_callback(key, state)

    def _hl(self, kind, idx=None):
        if self.hl_callback:
            self.hl_callback(kind, idx)
            d = self.delay_getter() if self.delay_getter else 0.0
            if d > 0:
                time.sleep(d)

    # ---- Eq (5) ------------------------------------------------------------------------
    def random_set_G(self):
        """Random G: fill the diagonal boxes (mutually non-conflicting, so the model is always feasible)."""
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

    # ---- model -------------------------------------------------------------------------
    def generate(self):
        n, s = self.size, self.sub_size
        R = range(n)
        K = range(1, n + 1)
        prob = pulp.LpProblem("Sudoku_Puzzle_Generation_Ates_Cavdur", pulp.LpMinimize)

        self._step("vars", "running"); self._status("MILP: Initializing variables x, y, u, v ...")
        x = pulp.LpVariable.dicts("x", (R, R, K), 0, 1, pulp.LpBinary)          # (19)
        y = pulp.LpVariable.dicts("y", (R, R), 0, 1, pulp.LpBinary)             # (20)
        u = pulp.LpVariable.dicts("u", (R, R, K), 0, 1, pulp.LpBinary)          # (21)
        v = pulp.LpVariable.dicts("v", (R, R), 0, n, pulp.LpInteger)            # (22)
        self._step("vars", "done")

        # (4) every cell holds exactly one value
        self._step("eq4", "running"); self._status("MILP: Eq (4) one value per cell ...")
        self._hl("all")
        for i in R:
            for j in R:
                prob += pulp.lpSum(x[i][j][k] for k in K) == 1                  # (4)
        self._step("eq4", "done")

        # (1) rows
        self._step("eq1", "running"); self._status("MILP: Eq (1) rows ...")
        for i in R:
            self._hl("row", i)
            for k in K:
                prob += pulp.lpSum(x[i][j][k] for j in R) == 1                  # (1)
        self._step("eq1", "done")

        # (2) columns
        self._step("eq2", "running"); self._status("MILP: Eq (2) columns ...")
        for j in R:
            self._hl("col", j)
            for k in K:
                prob += pulp.lpSum(x[i][j][k] for i in R) == 1                  # (2)
        self._step("eq2", "done")

        # (3) sub-matrices
        self._step("eq3", "running"); self._status("MILP: Eq (3) sub-matrices ...")
        for p in range(s):
            for q in range(s):
                self._hl("box", (p, q))
                for k in K:
                    prob += pulp.lpSum(x[p * s + a][q * s + b][k]
                                       for a in range(s) for b in range(s)) == 1   # (3)
        self._step("eq3", "done")

        # (5) random given cells G
        self._step("eq5", "running"); self._status("MILP: Random set G, Eq (5) ...")
        g_grid = self.random_set_G()
        self._hl("none")
        if self.g_callback:
            self.g_callback(g_grid.copy())      # GUI draws the random numbers
            time.sleep(max(1.5, (self.delay_getter() if self.delay_getter else 0) * 100))
        for (i, j, k) in self.G:
            prob += x[i][j][k] == 1                                             # (5)
        self._step("eq5", "done")

        # (9)-(11) number of shown cells per row / column / sub-matrix
        self._step("eq9_11", "running"); self._status("MILP: Eq (9)-(11) clues per row / column / sub-matrix ...")
        for i in R:
            self._hl("row", i)
            prob += pulp.lpSum(y[i][j] for j in R) >= self.n_C_min              # (9)
            prob += pulp.lpSum(y[i][j] for j in R) <= self.n_C_max
        for j in R:
            self._hl("col", j)
            prob += pulp.lpSum(y[i][j] for i in R) >= self.n_R_min              # (10)
            prob += pulp.lpSum(y[i][j] for i in R) <= self.n_R_max
        for p in range(s):
            for q in range(s):
                self._hl("box", (p, q))
                box = pulp.lpSum(y[p * s + a][q * s + b] for a in range(s) for b in range(s))
                prob += box >= self.n_S_min                                     # (11)
                prob += box <= self.n_S_max
        self._step("eq9_11", "done")

        # (13)-(16) linearisation of x*y and digit counts
        self._step("eq13_16", "running"); self._status("MILP: Eq (13)-(16) linearisation of x*y ...")
        self._hl("all")
        for i in R:
            for j in R:
                for k in K:
                    # NOTE: the paper prints (13) as an equality, which would force y = 1 everywhere.
                    # The valid linearisation of u = x*y is the inequality below.
                    prob += u[i][j][k] >= x[i][j][k] + y[i][j] - 1              # (13)
                    prob += u[i][j][k] <= x[i][j][k]                            # (14)
                    prob += u[i][j][k] <= y[i][j]                               # (15)
        for k in K:
            tot = pulp.lpSum(u[i][j][k] for i in R for j in R)
            prob += tot >= self.n_K_min                                         # (16)
            prob += tot <= self.n_K_max
        self._step("eq13_16", "done")

        # (17) v = sum k * x
        self._step("eq17", "running"); self._status("MILP: Eq (17) v = sum k*x ...")
        for i in R:
            for j in R:
                prob += v[i][j] == pulp.lpSum(k * x[i][j][k] for k in K)        # (17)
        self._step("eq17", "done")

        # (18) objective: minimise the number of shown cells (+ tiny noise so grids differ between runs)
        self._step("eq18", "running"); self._status("MILP: Eq (18) objective ...")
        obj = pulp.lpSum(y[i][j] for i in R for j in R)
        if self.randomize:
            obj += pulp.lpSum(1e-4 * random.random() * x[i][j][k] for i in R for j in R for k in K)
        prob += obj
        self._step("eq18", "done")

        # solve
        self._step("solve", "running"); self._status("MILP: Solver running ...")
        self._hl("none")
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=self.time_limit))
        status = pulp.LpStatus[prob.status]
        self._step("solve", "done" if status in ("Optimal", "Not Solved") else "failed")

        self._step("read", "running")
        try:
            for i in R:
                for j in R:
                    self.grid[i][j] = int(round(pulp.value(v[i][j])))
                    self.mask[i][j] = int(round(pulp.value(y[i][j])))
        except TypeError:
            self._step("read", "failed"); self._status("MILP: Failed to find solution.")
            return False

        if not self._valid():
            self._step("read", "failed"); self._status("MILP: Failed to find solution.")
            return False

        self._step("read", "done")
        self._status(f"MILP: {status} - {int(self.mask.sum())} clues selected.")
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


class VisualizedUniquenessSolver:
    def __init__(self, fixed_grid, update_callback, stop_event, pause_event, delay_getter):
        self.grid = fixed_grid.copy()
        self.size = GameConfig.SIZE
        self.sub_size = GameConfig.SUB_SIZE
        self.update_callback = update_callback
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.delay_getter = delay_getter
        self.found_solutions = []

    def is_valid(self, r, c, num):
        if num in self.grid[r, :] or num in self.grid[:, c]: return False
        sr, sc = self.sub_size * (r // self.sub_size), self.sub_size * (c // self.sub_size)
        if num in self.grid[sr:sr+self.sub_size, sc:sc+self.sub_size]: return False
        return True

    def solve(self):
        if self.stop_event.is_set(): return
        if len(self.found_solutions) >= 2: return 
        
        self.pause_event.wait()

        empty = self.find_empty()
        if not empty:
            self.found_solutions.append(self.grid.copy())
            return 

        r, c = empty
        for num in range(1, self.size + 1):
            if self.is_valid(r, c, num):
                self.grid[r][c] = num
                if self.update_callback:
                    self.update_callback(self.grid.copy())
                    delay = self.delay_getter()
                    if delay > 0: time.sleep(delay)

                self.solve()
                
                if len(self.found_solutions) >= 2: return 
                if self.stop_event.is_set(): return

                self.grid[r][c] = 0
                if self.update_callback:
                    self.update_callback(self.grid.copy())

    def find_empty(self):
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == 0: return (r, c)
        return None

class SudokuMILPGeneratorPhase2Only:
    def __init__(self, full_grid, size=9, difficulty="Medium"):
        self.size = size
        self.sub_size = int(math.sqrt(size))
        self.full_solution = full_grid.copy()
        self.puzzle_grid = np.zeros((size, size), dtype=int)   
        self.puzzle_mask = np.zeros((size, size), dtype=int)   
        
        if difficulty == "Easy": self.min_show, self.max_show = 4, 6
        elif difficulty == "Medium": self.min_show, self.max_show = 3, 5
        else: self.min_show, self.max_show = 2, 4

    def phase2_create_puzzle(self):
        prob = pulp.LpProblem("Phase2_Pattern", pulp.LpMinimize)
        rows = cols = range(1, self.size + 1)
        shown = pulp.LpVariable.dicts("Shown", (rows, cols), 0, 1, pulp.LpInteger)

        for r in rows:
            prob += pulp.lpSum([shown[r][c] for c in cols]) >= self.min_show
            prob += pulp.lpSum([shown[r][c] for c in cols]) <= self.max_show
        for c in cols:
            prob += pulp.lpSum([shown[r][c] for r in rows]) >= self.min_show
            prob += pulp.lpSum([shown[r][c] for r in rows]) <= self.max_show

        for r_box in range(0, self.size, self.sub_size):
            for c_box in range(0, self.size, self.sub_size):
                box_vars = [shown[r_box+i][c_box+j] for i in range(1, self.sub_size+1) for j in range(1, self.sub_size+1)]
                prob += pulp.lpSum(box_vars) >= self.min_show

        prob += pulp.lpSum([ (1 + 0.1 * random.random()) * shown[r][c] for r in rows for c in cols])
        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        if pulp.LpStatus[prob.status] == 'Optimal':
            for r in rows:
                for c in cols:
                    if pulp.value(shown[r][c]) == 1:
                        self.puzzle_mask[r-1][c-1] = 1
                        self.puzzle_grid[r-1][c-1] = self.full_solution[r-1][c-1]
                    else:
                        self.puzzle_mask[r-1][c-1] = 0
                        self.puzzle_grid[r-1][c-1] = 0
            return True
        return False

# ==============================================================================
# 3. DESIGNERS & SOLVERS (STRICT NO-OVERLAP)
# ==============================================================================
class ConstraintDesignerBase:
    def __init__(self, base_grid, counts, size=9, status_callback=None, stop_event=None):
        self.grid = base_grid
        self.size = size
        self.n_cages, self.n_thermos, self.n_modulos = counts
        self.total_items = self.n_cages + self.n_thermos + self.n_modulos
        self.gene_len = self.total_items * 2 
        self.status_callback = status_callback
        self.stop_event = stop_event 

        self.cage_templates = [
            [(0,0), (0,1)],          # 2-Horizontal
            [(0,0), (1,0)],          # 2-Vertical
            [(0,0), (0,1), (0,2)],   # 3-Horizontal
            [(0,0), (1,0), (2,0)],   # 3-Vertical
            [(0,0), (0,1), (1,0)],   # L-Shape Small
            [(0,0), (0,1), (1,0), (1,1)] # Square
        ]

    def decode(self, ind):
        """
        แปลง Chromosome ให้เป็นกติกาพิเศษโดย **ห้ามทับกัน 100%** (Strict Non-overlapping)
        """
        coords = []
        for i in range(0, len(ind), 2):
            coords.append((ind[i], ind[i+1]))
        
        cages, thermos, modulos = [], [], {}
        used_cells = set()
        
        cage_colors = ["#D32F2F", "#1976D2", "#388E3C", "#E65100", "#7B1FA2", "#00838F"]
        thermo_colors = ["#64B5F6", "#FFB74D", "#81C784", "#FF8A65", "#BA68C8", "#4DB6AC"]
        
        idx_cage_end = self.n_cages
        idx_thermo_end = self.n_cages + self.n_thermos

        # 1. Decode Cages (Strictly non-overlapping)
        for i in range(0, idx_cage_end):
            r, c = coords[i]
            template_idx = (r * c + r + c) % len(self.cage_templates)
            template = self.cage_templates[template_idx]
            
            current_cage = []
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if (nr, nc) not in used_cells:
                        current_cage.append((nr, nc))

            if len(current_cage) >= 2:
                s = sum(self.grid[x][y] for x, y in current_cage)
                cages.append((s, current_cage, cage_colors[i % len(cage_colors)]))
                used_cells.update(current_cage)
            elif len(current_cage) == 1 and (r, c) not in used_cells:
                cages.append((self.grid[r][c], [(r, c)], cage_colors[i % len(cage_colors)]))
                used_cells.add((r, c))

        # 2. Decode Thermos (Strictly non-overlapping)
        for i in range(idx_cage_end, idx_thermo_end):
            r, c = coords[i]
            if (r, c) in used_cells:
                free = [(x, y) for x in range(self.size) for y in range(self.size) if (x, y) not in used_cells]
                if free: r, c = free[0]
                else: continue
            
            path = self.run_dfs_thermo(r, c, used_cells)
            if len(path) > 1:
                t_col = thermo_colors[(i - idx_cage_end) % len(thermo_colors)]
                thermos.append((path, t_col))
                used_cells.update(path)

        # 3. Decode Modulos (Strictly non-overlapping)
        for i in range(idx_thermo_end, len(coords)):
            r, c = coords[i]
            if (r, c) in used_cells:
                free = [(x, y) for x in range(self.size) for y in range(self.size) if (x, y) not in used_cells]
                if free: r, c = free[0]
                else: continue
            
            modulos[(r, c)] = (2, self.grid[r][c] % 2)
            used_cells.add((r, c))

        return cages, thermos, modulos

    def run_dfs_thermo(self, r, c, used_cells, max_len=5):
        if (r, c) in used_cells: return [(r, c)]
        stack = [(r, c, [(r, c)])]
        best_path = [(r, c)]
        iterations = 0
        while stack and iterations < 50:
            cr, cc, path = stack.pop()
            iterations += 1
            if len(path) > len(best_path): best_path = list(path)
            if len(path) >= max_len: break
            
            neighbors = [(cr-1, cc), (cr+1, cc), (cr, cc-1), (cr, cc+1),
                         (cr-1, cc-1), (cr-1, cc+1), (cr+1, cc-1), (cr+1, cc+1)]
            for nr, nc in neighbors:
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if (nr, nc) not in path and (nr, nc) not in used_cells:
                        if self.grid[nr][nc] > self.grid[cr][cc]:
                            stack.append((nr, nc, path + [(nr, nc)]))
        return best_path

    def eval_layout(self, ind):
        """
        ประเมินจาก "พิกัดดิบ" ของ Chromosome โดยตรง ไม่เรียก decode()
        อัลกอริทึมจึงค้นหาได้อิสระ (พิกัดซ้ำได้) และถูกลงโทษผ่าน P(x) เอง
        decode() จะถูกเรียกครั้งเดียวตอน Phase V เพื่อแปลงพิกัดเป็นรูปร่างและแก้การทับ
          S(x) สมมาตรหมุน 180 องศา  B(x) กระจายตัวระหว่าง sub-grid  P(x) สัดส่วนพิกัดที่ไม่ซ้ำกัน
        """
        sub = int(math.sqrt(self.size))
        points = [(ind[i], ind[i + 1]) for i in range(0, len(ind), 2)]
        unique_pts = set(points)
        total_count = len(points)

        # P(x): พิกัดที่ไม่ซ้ำกัน / พิกัดทั้งหมด
        f_overlap = len(unique_pts) / total_count if total_count > 0 else 1.0

        # B(x): กระจายตัวระหว่าง sub-grid (นับจากพิกัดที่ไม่ซ้ำ)
        sub_counts = [0] * self.size
        for r, c in unique_pts:
            sub_counts[(r // sub) * sub + (c // sub)] += 1
        box_range = max(sub_counts) - min(sub_counts)
        f_balance = 1.0 - (box_range / max(1, len(unique_pts))) if unique_pts else 0.0

        # S(x): คู่พิกัดที่สะท้อนผ่านจุดศูนย์กลางกริด
        processed = set()
        symmetric_pairs = 0
        for (r, c) in unique_pts:
            if (r, c) in processed: continue
            mirror = (self.size - 1 - r, self.size - 1 - c)
            processed.add((r, c))
            if mirror == (r, c): continue
            if mirror in unique_pts:
                symmetric_pairs += 1
                processed.add(mirror)
        max_pairs = max(1, len(unique_pts) // 2)
        f_symmetry = min(1.0, symmetric_pairs / max_pairs)

        ind.f_symmetry = f_symmetry
        ind.f_balance = f_balance
        ind.f_space = f_overlap

        fitness = (GameConfig.WEIGHT_SYMMETRY * f_symmetry +
                   GameConfig.WEIGHT_BALANCE * f_balance +
                   GameConfig.WEIGHT_SPACE * f_overlap)
        return (fitness,)

class ConstraintDesignerGA(ConstraintDesignerBase):
    def __init__(self, base_grid, counts, size=9, status_callback=None, stop_event=None):
        super().__init__(base_grid, counts, size, status_callback, stop_event)
        if not hasattr(creator, "DesignFitnessMax"):
            creator.create("DesignFitnessMax", base.Fitness, weights=(1.0,))
            creator.create("DesignIndividual", list, fitness=creator.DesignFitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_coord", random.randint, 0, self.size - 1)
        self.toolbox.register("individual", tools.initRepeat, creator.DesignIndividual,
                              self.toolbox.attr_coord, n=self.gene_len)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self.eval_layout)

        self.fitness_history, self.symmetry_history = [], []
        self.balance_history, self.space_history = [], []
        self.stop_reason_code = "MAX_GEN"
        self.stall_limit = None     # ถ้ากำหนด -> หยุดเมื่อ best ไม่ดีขึ้นครบจำนวนรุ่นนี้
        self.final_pop = []

    @staticmethod
    def tournament_selection(pop, k):
        contenders = random.sample(pop, k)
        return max(contenders, key=lambda x: x.fitness.values[0])

    @staticmethod
    def crossover(c1, c2):
        p1, p2 = sorted(random.sample(range(len(c1)), 2))
        end = p2 + 1
        c1[p1:end], c2[p1:end] = c2[p1:end], c1[p1:end]
        return c1, c2

    def mutate(self, ind):
        prob = 1.0 / len(ind)
        for i in range(len(ind)):
            if random.random() < prob:
                ind[i] = random.randint(0, self.size - 1)
        return ind

    @staticmethod
    def _best(pop, elite_count):
        return pop[0] if elite_count > 0 else max(pop, key=lambda x: x.fitness.values[0])

    def search(self):
        POP = GameConfig.DESIGN_POP_SIZE
        elite_count = int(POP * GameConfig.DESIGN_MAINTAIN)
        num_new = POP - elite_count

        pop = self.toolbox.population(n=POP)
        for ind in pop:
            ind.fitness.values = self.toolbox.evaluate(ind)

        self.fitness_history, self.symmetry_history = [], []
        self.balance_history, self.space_history = [], []
        self.stop_reason_code = "MAX_GEN"
        start_time = time.time()
        best_so_far = -float('inf'); stall = 0

        if self.status_callback:
            self.status_callback(f"GA: Pop {POP}, Max Gen {GameConfig.DESIGN_GENS}, Elite {elite_count}")

        for g in range(GameConfig.DESIGN_GENS):
            if self.stop_event and self.stop_event.is_set():
                self.stop_reason_code = "STOPPED"; break
            if time.time() - start_time > GameConfig.DESIGN_MAX_DURATION:
                self.stop_reason_code = "TIME_LIMIT"
                if self.status_callback: self.status_callback("GA: Time limit reached.")
                break

            elites = sorted(pop, key=lambda x: x.fitness.values[0], reverse=True)[:elite_count]
            offspring = [self.toolbox.clone(
                self.tournament_selection(pop, GameConfig.TOURNAMENT_SIZE)) for _ in range(num_new)]

            for i in range(0, num_new - 1, 2):
                if random.random() < GameConfig.DESIGN_CROSSOVER_RATE:
                    self.crossover(offspring[i], offspring[i + 1])
                    del offspring[i].fitness.values, offspring[i + 1].fitness.values

            for mutant in offspring:
                if random.random() < GameConfig.DESIGN_MUTATION_RATE:
                    self.mutate(mutant)
                    del mutant.fitness.values

            for ind in offspring:
                if not ind.fitness.valid:
                    ind.fitness.values = self.toolbox.evaluate(ind)

            pop = elites + offspring

            best = self._best(pop, elite_count)
            best_fit = best.fitness.values[0]
            self.fitness_history.append(best_fit)
            self.symmetry_history.append(best.f_symmetry)
            self.balance_history.append(best.f_balance)
            self.space_history.append(best.f_space)

            if self.status_callback:
                self.status_callback((g, best_fit, list(best)))

            if best_fit > best_so_far + 1e-9:
                best_so_far = best_fit; stall = 0
            else:
                stall += 1
            if self.stall_limit and stall >= self.stall_limit:
                self.stop_reason_code = "STALL"
                break

            if best_fit >= 1.0:
                self.stop_reason_code = "OPTIMAL"
                break

        self.final_pop = pop
        return self._best(pop, elite_count)

    def run(self):
        best_ind = self.search()
        return self.decode(best_ind)


class ConstraintDesignerPSO(ConstraintDesignerBase):
    """
    PSO สำหรับ Chromosome แบบจำนวนเต็ม (พิกัด 0..size-1)
    อนุภาคเก็บตำแหน่งแบบ float แล้ว round ตอนประเมินผล
    seed_population: genome จาก GA เพื่อให้ PSO เริ่มต่อจากคำตอบเดิม
    """
    def __init__(self, base_grid, counts, size=9, status_callback=None, stop_event=None,
                 seed_population=None, gen_offset=0, time_limit=None):
        super().__init__(base_grid, counts, size, status_callback, stop_event)
        if not hasattr(creator, "DesignFitnessMax"):
            creator.create("DesignFitnessMax", base.Fitness, weights=(1.0,))
            creator.create("DesignIndividual", list, fitness=creator.DesignFitnessMax)
        self.seed_population = seed_population or []
        self.gen_offset = gen_offset
        self.time_limit = GameConfig.DESIGN_MAX_DURATION if time_limit is None else time_limit
        self.fitness_history, self.symmetry_history = [], []
        self.balance_history, self.space_history = [], []
        self.stop_reason_code = "MAX_ITER"

    def _make_ind(self, pos):
        hi = self.size - 1
        ind = creator.DesignIndividual(min(hi, max(0, int(round(p)))) for p in pos)
        ind.fitness.values = self.eval_layout(ind)
        return ind

    def search(self):
        S, iters = GameConfig.PSO_SWARM_SIZE, GameConfig.PSO_ITERS
        n, hi = self.gene_len, float(self.size - 1)
        vmax = max(1.0, GameConfig.PSO_VMAX_RATIO * hi)
        w_max, w_min = GameConfig.PSO_W_MAX, GameConfig.PSO_W_MIN
        c1, c2 = GameConfig.PSO_C1, GameConfig.PSO_C2

        pos = [[random.uniform(0, hi) for _ in range(n)] for _ in range(S)]
        for i, g in enumerate(self.seed_population[:S]):       # อนุภาคที่ seed จาก GA
            pos[i] = [float(x) for x in g]
        vel = [[random.uniform(-vmax, vmax) for _ in range(n)] for _ in range(S)]

        pbest_pos = [p[:] for p in pos]
        pbest_ind = [self._make_ind(p) for p in pos]
        gi = max(range(S), key=lambda i: pbest_ind[i].fitness.values[0])
        gbest_pos, gbest_ind = pbest_pos[gi][:], pbest_ind[gi]

        self.fitness_history, self.symmetry_history = [], []
        self.balance_history, self.space_history = [], []
        self.stop_reason_code = "MAX_ITER"
        start = time.time()
        if self.status_callback:
            self.status_callback(f"PSO: Swarm {S}, Max Iter {iters}, seeded {min(S, len(self.seed_population))}")

        for it in range(iters):
            if self.stop_event and self.stop_event.is_set():
                self.stop_reason_code = "STOPPED"; break
            if time.time() - start > self.time_limit:
                self.stop_reason_code = "TIME_LIMIT"; break

            w = w_max - (w_max - w_min) * it / max(1, iters - 1)
            for i in range(S):
                for d in range(n):
                    r1, r2 = random.random(), random.random()
                    v = (w * vel[i][d]
                         + c1 * r1 * (pbest_pos[i][d] - pos[i][d])
                         + c2 * r2 * (gbest_pos[d] - pos[i][d]))
                    v = max(-vmax, min(vmax, v))
                    vel[i][d] = v
                    pos[i][d] = max(0.0, min(hi, pos[i][d] + v))

                ind = self._make_ind(pos[i])
                if ind.fitness.values[0] > pbest_ind[i].fitness.values[0]:
                    pbest_ind[i], pbest_pos[i] = ind, pos[i][:]
                    if ind.fitness.values[0] > gbest_ind.fitness.values[0]:
                        gbest_ind, gbest_pos = ind, pos[i][:]

            best_fit = gbest_ind.fitness.values[0]
            self.fitness_history.append(best_fit)
            self.symmetry_history.append(gbest_ind.f_symmetry)
            self.balance_history.append(gbest_ind.f_balance)
            self.space_history.append(gbest_ind.f_space)
            if self.status_callback:
                self.status_callback((self.gen_offset + it, best_fit, list(gbest_ind)))
            if best_fit >= 1.0:
                self.stop_reason_code = "OPTIMAL"; break

        return gbest_ind

    def run(self):
        return self.decode(self.search())


class ConstraintDesignerHybrid(ConstraintDesignerBase):
    """
    GA ก่อน -> ถ้า best ไม่ดีขึ้นต่อเนื่อง HYBRID_STALL_GENS รุ่น
    ส่งประชากร GA ที่ดีที่สุดไปเป็นอนุภาคเริ่มต้นของ PSO ให้ทำต่อ
    """
    def __init__(self, base_grid, counts, size=9, status_callback=None, stop_event=None):
        super().__init__(base_grid, counts, size, status_callback, stop_event)
        self.base_grid, self.counts = base_grid, counts
        self.ga = ConstraintDesignerGA(base_grid, counts, size, status_callback, stop_event)
        self.ga.stall_limit = GameConfig.HYBRID_STALL_GENS
        self.pso = None
        self.fitness_history, self.symmetry_history = [], []
        self.balance_history, self.space_history = [], []
        self.stop_reason_code = "MAX_GEN"
        self.switch_gen = None

    def search(self):
        t0 = time.time()
        best = self.ga.search()
        self.fitness_history = list(self.ga.fitness_history)
        self.symmetry_history = list(self.ga.symmetry_history)
        self.balance_history = list(self.ga.balance_history)
        self.space_history = list(self.ga.space_history)
        self.stop_reason_code = self.ga.stop_reason_code

        if self.ga.stop_reason_code == "STALL":
            self.switch_gen = len(self.ga.fitness_history)
            if self.status_callback:
                self.status_callback(f"GA stalled at gen {self.switch_gen} -> switching to PSO")
            S = GameConfig.PSO_SWARM_SIZE
            ranked = sorted(self.ga.final_pop, key=lambda x: x.fitness.values[0], reverse=True)
            seeds = [list(ind) for ind in ranked[:max(1, S // 2)]]   # ครึ่งหนึ่ง seed ที่เหลือสุ่มใหม่
            remaining = GameConfig.DESIGN_MAX_DURATION - (time.time() - t0)
            self.pso = ConstraintDesignerPSO(
                self.base_grid, self.counts, self.size, self.status_callback, self.stop_event,
                seed_population=seeds, gen_offset=self.switch_gen, time_limit=max(0, remaining))
            pso_best = self.pso.search()
            self.fitness_history += self.pso.fitness_history
            self.symmetry_history += self.pso.symmetry_history
            self.balance_history += self.pso.balance_history
            self.space_history += self.pso.space_history
            self.stop_reason_code = "PSO_" + self.pso.stop_reason_code
            if pso_best.fitness.values[0] >= best.fitness.values[0]:
                best = pso_best
        return best

    def run(self):
        return self.decode(self.search())


def make_designer(algo, grid, counts, size, status_callback=None, stop_event=None):
    if algo == "PSO":
        return ConstraintDesignerPSO(grid, counts, size, status_callback, stop_event)
    if algo == "GA+PSO":
        return ConstraintDesignerHybrid(grid, counts, size, status_callback, stop_event)
    return ConstraintDesignerGA(grid, counts, size, status_callback, stop_event)

# ==============================================================================
# 4. SOLVER ENGINES
# ==============================================================================
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
solver_toolbox = base.Toolbox()

def create_smart_individual():
    size = GameConfig.SIZE; ind = []; grid = GameConfig.CURRENT_FIXED.copy()
    for r in range(size):
        existing = set(grid[r]) - {0}; missing = list(set(range(1, size + 1)) - existing); random.shuffle(missing)
        row_vals = []; m_idx = 0
        for c in range(size):
            if grid[r][c] != 0: row_vals.append(grid[r][c])
            else: row_vals.append(missing[m_idx]); m_idx += 1
        ind.extend(row_vals)
    return creator.Individual(ind)

def eval_sudoku(individual, cages, thermos, modulos):
    size = GameConfig.SIZE; sub_size = GameConfig.SUB_SIZE; grid = np.array(individual).reshape((size, size)); penalty = 0
    for c in range(size):
        u = np.unique(grid[:, c])
        penalty += (size - len(u)) * 100
    
    for r in range(0, size, sub_size):
        for c in range(0, size, sub_size):
            box = grid[r:r+sub_size, c:c+sub_size].flatten()
            penalty += (size - len(set(box))) * 100
            
    for target, coords, _ in cages:
        s = sum(grid[r][c] for r, c in coords)
        if s != target: penalty += abs(target - s) * 5 + 20
        if len(set(grid[r][c] for r, c in coords)) != len(coords): penalty += 50

    for item in thermos:
        path = item[0] if isinstance(item, tuple) else item
        vals = [grid[r][c] for r, c in path]
        for i in range(len(vals)-1):
            if vals[i] >= vals[i+1]: penalty += 20

    for (r,c), (d, rem) in modulos.items():
        if grid[r][c] % d != rem: penalty += 50
    return (penalty,)

def smart_mutate(individual, indpb):
    size = GameConfig.SIZE; fixed = GameConfig.CURRENT_FIXED
    for r in range(size):
        if random.random() < indpb:
            mutable = [c for c in range(size) if fixed[r][c] == 0]
            if len(mutable) >= 2:
                swaps = 1 if size <=9 else random.randint(1, 3); 
                for _ in range(swaps):
                    c1, c2 = random.sample(mutable, 2); i1, i2 = r*size+c1, r*size+c2
                    individual[i1], individual[i2] = individual[i2], individual[i1]
    return individual,

def cxUniformRowSwap(ind1, ind2):
    size = GameConfig.SIZE
    for r in range(size):
        if random.random() < 0.5:
            start, end = r*size, (r+1)*size
            ind1[start:end], ind2[start:end] = ind2[start:end], ind1[start:end]
    return ind1, ind2

class BacktrackingSolver:
    def __init__(self, fixed_grid, cages, thermos, modulos, time_limit=300, stop_event=None):
        self.grid = fixed_grid.copy(); self.size = GameConfig.SIZE; self.sub_size = GameConfig.SUB_SIZE
        self.cages, self.thermos, self.modulos = cages, thermos, modulos
        self.steps = 0; self.start_time = time.time(); self.time_limit = time_limit
        self.timed_out = False; self.stop_event = stop_event; self.found_solutions = [] 
        self.cell_cage_map = {}
        for sum_target, cells, _ in self.cages:
            for r, c in cells: self.cell_cage_map[(r,c)] = (sum_target, cells)
        self.thermo_prev = {} 
        for item in self.thermos:
            path = item[0] if isinstance(item, tuple) else item
            for i in range(1, len(path)): curr, prev = path[i], path[i-1]; self.thermo_prev[curr] = prev

    def is_valid(self, r, c, num):
        if num in self.grid[r, :] or num in self.grid[:, c]: return False
        sr, sc = self.sub_size * (r // self.sub_size), self.sub_size * (c // self.sub_size)
        if num in self.grid[sr:sr+self.sub_size, sc:sc+self.sub_size]: return False
        if (r,c) in self.modulos:
            div, rem = self.modulos[(r,c)]
            if num % div != rem: return False
        if (r,c) in self.thermo_prev:
            pr, pc = self.thermo_prev[(r,c)]
            pval = self.grid[pr][pc]
            if pval != 0 and num <= pval: return False 
        if (r,c) in self.cell_cage_map:
            target, cells = self.cell_cage_map[(r,c)]
            current_sum = num; is_full = True
            for cr, cc in cells:
                if (cr, cc) != (r, c):
                    val = self.grid[cr][cc]
                    if val == 0: is_full = False
                    else: current_sum += val
            if current_sum > target: return False 
            if is_full and current_sum != target: return False 
        return True

    def solve(self):
        self.steps += 1
        if self.steps % 2000 == 0: 
            if time.time() - self.start_time > self.time_limit: self.timed_out = True; return False
            if self.stop_event and self.stop_event.is_set(): self.timed_out = True; return False
        empty_loc = self.find_empty()
        if not empty_loc: return True 
        r, c = empty_loc
        for num in range(1, self.size + 1):
            if self.is_valid(r, c, num):
                self.grid[r][c] = num
                if self.solve(): return True
                self.grid[r][c] = 0
        return False

    def find_empty(self):
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == 0: return (r, c)
        return None

solver_toolbox.register("individual", create_smart_individual)
solver_toolbox.register("population", tools.initRepeat, list, solver_toolbox.individual)
solver_toolbox.register("evaluate", eval_sudoku)
solver_toolbox.register("mate", cxUniformRowSwap) 
solver_toolbox.register("mutate", smart_mutate) 
solver_toolbox.register("select", tools.selTournament, tournsize=3)

# ==============================================================================
# 5. GUI APPLICATION
# ==============================================================================
class ResearchSudokuApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku Research: Algorithm Tuner & Analytics")
        self.root.geometry("1550x950")
        
        self.grid_pool = {}      
        self.designed_pool = {}  
        
        self.cages, self.thermos, self.modulos = [], [], {}
        self.fixed_grid = None; self.full_solution = None; self.milp_gen_instance = None 
        self.plot_lines = {}; self.results_store = {}
        self.history_data = [] 
        self.is_running = False; self.current_run_params = "" 
        self.last_phase5_item_id = None 
        self.current_designer = None 
        self.temp_best_genome = None
        self.temp_structures = None

        self.var_phase1_delay = tk.DoubleVar(value=0.01) 
        self.pause_event = threading.Event()
        self.pause_event.set()
        
        self.current_step = 0 
        self.step_descriptions = {
            0: "1. Start: Ready to initialize variables",
            1: "2. Phase I: LP (Eq 1-5, 9-22): Full Matrix + Clue Pattern",
            2: "3. Phase II: Reveal Clue Pattern y / Holes (Visualized)",
            3: "4. Phase III: Check Initial Uniqueness (Visualized)",
            4: "5. Phase IV: Layout Optimization (Coordinates)",
            5: "6. Phase V: Instantiate Constraints (Shapes/Paths)",
            6: "7. Phase VI: Calculate Logic (Values/Colors)"
        }
        self.batch_total = 0; self.batch_current = 0
        self.msg_queue = queue.Queue(); self.stop_event = threading.Event()
        self.preview_mask = None 
        self.paper_mask = None          # y from the combined MILP (Phase I)
        self.p1_view_grid = None        # what the canvas shows during Phase I (G numbers / solution)
        self.step_rows = {}             # step key -> (icon_label, text_label)
        self.setup_layout(); self.update_presets()

    def setup_layout(self):
        left = tk.Frame(self.root, width=480, bg="#f0f0f0", padx=10, pady=10); left.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(left, text="1. Problem Config", bg="#f0f0f0", font="Arial 11 bold").pack(anchor="w", pady=(0, 5))
        frm_basic = tk.Frame(left, bg="#f0f0f0"); frm_basic.pack(fill=tk.X)
        tk.Label(frm_basic, text="Size:", bg="#f0f0f0").pack(side=tk.LEFT)
        self.size_var = tk.StringVar(value="9x9")
        size_combo = ttk.Combobox(frm_basic, textvariable=self.size_var, values=["9x9", "16x16", "25x25"], state="readonly", width=7)
        size_combo.pack(side=tk.LEFT, padx=5); size_combo.bind("<<ComboboxSelected>>", self.update_presets)
        tk.Label(frm_basic, text="Preset:", bg="#f0f0f0").pack(side=tk.LEFT, padx=(10,0))
        self.diff_var = tk.StringVar(value="Easy")
        for d in ["Easy", "Medium", "Hard"]: tk.Radiobutton(frm_basic, text=d[0], variable=self.diff_var, value=d, bg="#f0f0f0", command=self.update_presets).pack(side=tk.LEFT)

        frm_step_ctrl = tk.LabelFrame(left, text="Step-by-Step Generation", bg="#E3F2FD", font="Arial 10 bold", padx=5, pady=5)
        frm_step_ctrl.pack(fill=tk.X, pady=10)
        self.lbl_step_status = tk.Label(frm_step_ctrl, text=self.step_descriptions[0], bg="#E3F2FD", fg="blue", font="Arial 10")
        self.lbl_step_status.pack(pady=5)
        
        self.frm_gen_ctrl = tk.Frame(frm_step_ctrl, bg="#E3F2FD")
        self.frm_gen_ctrl.pack(fill=tk.X, pady=2)
        tk.Label(self.frm_gen_ctrl, text="Delay (s):", bg="#E3F2FD").pack(side=tk.LEFT)
        tk.Entry(self.frm_gen_ctrl, textvariable=self.var_phase1_delay, width=6).pack(side=tk.LEFT, padx=5)
        self.btn_pause = tk.Button(self.frm_gen_ctrl, text="⏸ Pause", command=self.toggle_pause, width=8, bg="#FFC107", state="disabled")
        self.btn_pause.pack(side=tk.LEFT, padx=5)

        frm_btns = tk.Frame(frm_step_ctrl, bg="#E3F2FD"); frm_btns.pack(fill=tk.X)
        self.btn_back = tk.Button(frm_btns, text="<< Back", command=self.go_back_step, state="disabled", width=10); self.btn_back.pack(side=tk.LEFT, padx=2)
        self.btn_next = tk.Button(frm_btns, text="Next Step >>", command=self.go_next_step, bg="#4CAF50", fg="white", width=12); self.btn_next.pack(side=tk.LEFT, padx=2)
        self.btn_finish = tk.Button(frm_btns, text="Finish All", command=self.go_finish, bg="#FF9800", fg="white", width=10); self.btn_finish.pack(side=tk.LEFT, padx=2)
        tk.Button(frm_btns, text="Reset", command=self.reset_steps, bg="#F44336", fg="white").pack(side=tk.RIGHT, padx=2)

        self.frm_phase5 = tk.LabelFrame(left, text="Phase 4: Evolutionary Solver Options", bg="#f0f0f0", font="Arial 9 bold", padx=5, pady=5)
        self.frm_phase5.pack(fill=tk.X, pady=5)
        self.notebook_phase5 = ttk.Notebook(self.frm_phase5)
        self.notebook_phase5.pack(fill=tk.BOTH, expand=True)
        self.tab_options = tk.Frame(self.notebook_phase5, bg="#f0f0f0")
        self.notebook_phase5.add(self.tab_options, text="Options")

        frm_generic = tk.LabelFrame(self.tab_options, text="Generic", bg="#f0f0f0", fg="#333")
        frm_generic.pack(fill=tk.X, pady=2, padx=5)
        r1 = tk.Frame(frm_generic, bg="#f0f0f0"); r1.pack(fill=tk.X, pady=1)
        tk.Label(r1, text="Fitness", width=12, anchor="e", bg="#f0f0f0").pack(side=tk.LEFT)
        self.combo_fitness = ttk.Combobox(r1, values=["Maximize", "Minimize"], width=10, state="readonly"); self.combo_fitness.set("Maximize"); self.combo_fitness.pack(side=tk.LEFT, padx=5)
        r2 = tk.Frame(frm_generic, bg="#f0f0f0"); r2.pack(fill=tk.X, pady=1)
        tk.Label(r2, text="Runtime Limit", width=12, anchor="e", bg="#f0f0f0").pack(side=tk.LEFT)
        self.var_runtime_enable = tk.BooleanVar(value=True)
        tk.Checkbutton(r2, text="Enable", variable=self.var_runtime_enable, bg="#f0f0f0", command=self.toggle_runtime).pack(side=tk.LEFT, padx=5)
        r3 = tk.Frame(frm_generic, bg="#f0f0f0"); r3.pack(fill=tk.X, pady=1)
        tk.Label(r3, text="Max. Duration", width=12, anchor="e", bg="#f0f0f0").pack(side=tk.LEFT)
        self.ent_dur_h = tk.Spinbox(r3, from_=0, to=24, width=3); self.ent_dur_h.delete(0,"end"); self.ent_dur_h.insert(0,"0"); self.ent_dur_h.pack(side=tk.LEFT, padx=(5,0))
        tk.Label(r3, text="H", bg="#f0f0f0", font=("Arial", 8)).pack(side=tk.LEFT)
        self.ent_dur_m = tk.Spinbox(r3, from_=0, to=59, width=3); self.ent_dur_m.delete(0,"end"); self.ent_dur_m.insert(0,"5"); self.ent_dur_m.pack(side=tk.LEFT, padx=(5,0))
        tk.Label(r3, text="M", bg="#f0f0f0", font=("Arial", 8)).pack(side=tk.LEFT)

        frm_evo = tk.LabelFrame(self.tab_options, text="Evolutionary Solver", bg="#f0f0f0", fg="#333")
        frm_evo.pack(fill=tk.X, pady=2, padx=5)

        def add_row(parent, label, default, unit=""):
            row = tk.Frame(parent, bg="#f0f0f0"); row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=label, width=15, anchor="e", bg="#f0f0f0").pack(side=tk.LEFT)
            ent = tk.Entry(row, width=10, justify="center"); ent.insert(0, str(default)); ent.pack(side=tk.LEFT, padx=5)
            if unit: tk.Label(row, text=unit, bg="#f0f0f0").pack(side=tk.LEFT)
            return ent
        
        self.ent_design_pop = add_row(frm_evo, "Initial Pop", GameConfig.DESIGN_POP_SIZE)
        self.ent_design_gens = add_row(frm_evo, "Max. Gens", GameConfig.DESIGN_GENS)
        self.ent_design_cx = add_row(frm_evo, "Crossover (0-1)", GameConfig.DESIGN_CROSSOVER_RATE)
        self.ent_design_mut = add_row(frm_evo, "Mutation (0-1)", GameConfig.DESIGN_MUTATION_RATE)
        self.ent_maintain = add_row(frm_evo, "Elitism (0-1)", GameConfig.DESIGN_MAINTAIN)
        tk.Frame(frm_evo, height=1, bg="#ccc").pack(fill=tk.X, pady=3)
        self.ent_w1 = add_row(frm_evo, "w1 (สมมาตร)", GameConfig.WEIGHT_SYMMETRY)
        self.ent_w2 = add_row(frm_evo, "w2 (กระจาย)", GameConfig.WEIGHT_BALANCE)
        self.ent_w3 = add_row(frm_evo, "w3 (ไม่ทับ)", GameConfig.WEIGHT_SPACE)
        tk.Frame(frm_evo, height=1, bg="#ccc").pack(fill=tk.X, pady=3)
        self.ent_pso_swarm = add_row(frm_evo, "PSO Swarm", GameConfig.PSO_SWARM_SIZE)
        self.ent_pso_iters = add_row(frm_evo, "PSO Max Iter", GameConfig.PSO_ITERS)
        self.ent_pso_w     = add_row(frm_evo, "PSO w (start)", GameConfig.PSO_W_MAX)
        self.ent_pso_c1    = add_row(frm_evo, "PSO c1", GameConfig.PSO_C1)
        self.ent_pso_c2    = add_row(frm_evo, "PSO c2", GameConfig.PSO_C2)
        self.ent_stall     = add_row(frm_evo, "Stall Gens→PSO", GameConfig.HYBRID_STALL_GENS)

        frm_counts = tk.Frame(self.tab_options, bg="#f0f0f0", pady=5); frm_counts.pack(fill=tk.X)
        tk.Label(frm_counts, text="Targets:", bg="#f0f0f0", font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=5)
        tk.Label(frm_counts, text="Cage", bg="#f0f0f0").pack(side=tk.LEFT)
        self.spin_cages = tk.Spinbox(frm_counts, from_=0, to=150, width=4); self.spin_cages.pack(side=tk.LEFT)
        tk.Label(frm_counts, text="Thermo", bg="#f0f0f0").pack(side=tk.LEFT)
        self.spin_thermos = tk.Spinbox(frm_counts, from_=0, to=100, width=4); self.spin_thermos.pack(side=tk.LEFT)
        tk.Label(frm_counts, text="Mod", bg="#f0f0f0").pack(side=tk.LEFT)
        self.spin_modulos = tk.Spinbox(frm_counts, from_=0, to=100, width=4); self.spin_modulos.pack(side=tk.LEFT)

        self.tab_solvers = tk.Frame(self.notebook_phase5, bg="#f0f0f0")
        self.notebook_phase5.add(self.tab_solvers, text="Solvers")
        self.nb = ttk.Notebook(self.tab_solvers)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        tab_ga = tk.Frame(self.nb, bg="#e0f2f1", padx=5, pady=5); self.nb.add(tab_ga, text=" GA ")
        tk.Label(tab_ga, text="Pop Size:", bg="#e0f2f1").grid(row=0, column=0, sticky="e"); self.ent_ga_pop = tk.Entry(tab_ga, width=8); self.ent_ga_pop.insert(0,"600"); self.ent_ga_pop.grid(row=0, column=1)
        tk.Label(tab_ga, text="Max Gens:", bg="#e0f2f1").grid(row=0, column=2, sticky="e"); self.ent_ga_gen = tk.Entry(tab_ga, width=8); self.ent_ga_gen.insert(0,"1000"); self.ent_ga_gen.grid(row=0, column=3)
        tk.Label(tab_ga, text="Mutation:", bg="#e0f2f1").grid(row=1, column=0, sticky="e"); self.ent_ga_pm = tk.Entry(tab_ga, width=8); self.ent_ga_pm.insert(0,"0.1"); self.ent_ga_pm.grid(row=1, column=1)
        tk.Label(tab_ga, text="Crossover:", bg="#e0f2f1").grid(row=1, column=2, sticky="e"); self.ent_ga_pc = tk.Entry(tab_ga, width=8); self.ent_ga_pc.insert(0,"0.8"); self.ent_ga_pc.grid(row=1, column=3)
        tk.Label(tab_ga, text="Elitism:", bg="#e0f2f1").grid(row=2, column=0, sticky="e"); self.ent_ga_elite = tk.Entry(tab_ga, width=8); self.ent_ga_elite.insert(0,"5"); self.ent_ga_elite.grid(row=2, column=1)
        tk.Label(tab_ga, text="Time Limit:", bg="#e0f2f1").grid(row=2, column=2, sticky="e"); self.ent_ga_time = tk.Entry(tab_ga, width=8); self.ent_ga_time.insert(0,"300"); self.ent_ga_time.grid(row=2, column=3)
        tk.Button(tab_ga, text="Run Genetic Algorithm", command=lambda: self.init_batch_run("GA"), bg="#E91E63", fg="white").grid(row=3, column=0, columnspan=4, sticky="ew", pady=10)

        tab_ex = tk.Frame(self.nb, bg="#fbe9e7", padx=5, pady=5); self.nb.add(tab_ex, text=" Exact ")
        tk.Label(tab_ex, text="Max Time:", bg="#fbe9e7").grid(row=0, column=0); self.ent_ex_time = tk.Entry(tab_ex, width=10); self.ent_ex_time.insert(0, "300"); self.ent_ex_time.grid(row=0, column=1)
        tk.Button(tab_ex, text="Run Exact Solver", command=lambda: self.init_batch_run("Exact"), bg="#9C27B0", fg="white").grid(row=3, column=0, columnspan=4, sticky="ew", pady=10)

        self.tab_record = tk.Frame(self.notebook_phase5, bg="#f0f0f0")
        self.notebook_phase5.add(self.tab_record, text="Record")
        self.fig, self.ax = plt.subplots(figsize=(5, 2.5), dpi=100)
        self.ax.set_title("Optimization Progress"); self.ax.set_xlabel("Generation / Iteration"); self.ax.set_ylabel("Fitness Score"); self.ax.grid(True, linestyle='--', alpha=0.7) 
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.tab_record) 
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # --- ตาราง Style คล้าย Treeview ---
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.Treeview", background="#FFFFFF", foreground="#333333", rowheight=25, fieldbackground="#FFFFFF", font=("Arial", 9))
        style.map("Custom.Treeview", background=[("selected", "#4CAF50")])
        style.configure("Custom.Treeview.Heading", background="#E0E0E0", foreground="black", font=("Arial", 10, "bold"), relief="flat")

        frm_table = tk.Frame(self.tab_record, bg="#f0f0f0"); frm_table.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        cols = ("Algo", "Pen", "Gens", "Time", "Init", "Final", "Params")
        self.tree = ttk.Treeview(frm_table, columns=cols, show='headings', height=4, style="Custom.Treeview") 
        scrollbar = ttk.Scrollbar(frm_table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.tree.heading("Algo", text="Algo"); self.tree.column("Algo", width=80, anchor="center")
        self.tree.heading("Pen", text="Pen"); self.tree.column("Pen", width=50, anchor="center")
        self.tree.heading("Gens", text="Gen"); self.tree.column("Gens", width=50, anchor="center")
        self.tree.heading("Time", text="Time (s)"); self.tree.column("Time", width=60, anchor="center")
        self.tree.heading("Init", text="Init"); self.tree.column("Init", width=50, anchor="center") 
        self.tree.heading("Final", text="Final"); self.tree.column("Final", width=50, anchor="center") 
        self.tree.heading("Params", text="Parameters"); self.tree.column("Params", width=180, anchor="w")
        
        self.tree.tag_configure('oddrow', background="#F9F9F9")
        self.tree.tag_configure('evenrow', background="#FFFFFF")
        self.tree.bind("<<TreeviewSelect>>", self.on_result_select)

        frm_log = tk.Frame(self.tab_record, bg="#f0f0f0")
        frm_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.txt_genome_log = tk.Text(frm_log, height=6, bg="#1E1E1E", fg="#00FF00", font=("Consolas", 9))
        scroll_log = ttk.Scrollbar(frm_log, orient="vertical", command=self.txt_genome_log.yview)
        self.txt_genome_log.configure(yscrollcommand=scroll_log.set)
        
        self.txt_genome_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_log.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_genome_log.insert(tk.END, "Chromosome log will appear here...\n")

        tk.Button(left, text="👁️ Show Solution", command=self.pop_up_solution, bg="#607D8B", fg="white").pack(fill=tk.X, pady=2)
        frm_solve = tk.Frame(left, bg="#f0f0f0"); frm_solve.pack(fill=tk.X, pady=5)
        frm_batch = tk.Frame(frm_solve, bg="#f0f0f0"); frm_batch.pack(fill=tk.X, pady=(0, 5))
        tk.Label(frm_batch, text="Batch Runs:", bg="#f0f0f0").pack(side=tk.LEFT)
        self.ent_batch_runs = tk.Spinbox(frm_batch, from_=1, to=100, width=5); self.ent_batch_runs.pack(side=tk.LEFT, padx=5)
        self.ent_batch_runs.delete(0, "end"); self.ent_batch_runs.insert(0, "1")
        self.btn_stop = tk.Button(frm_solve, text="⛔ STOP", command=self.stop_solver, bg="#D32F2F", fg="white", state="disabled"); self.btn_stop.pack(fill=tk.X, pady=(5,1))
        
        frm_manage = tk.Frame(left, bg="#f0f0f0"); frm_manage.pack(fill=tk.X, pady=(5, 5))
        tk.Button(frm_manage, text="🧹 Clear", command=self.clear_history, bg="#607D8B", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        tk.Button(frm_manage, text="💾 Save Excel", command=self.save_to_excel, bg="#009688", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        tk.Button(frm_manage, text="☁️ Send to Game DB", command=self.send_to_mongodb, bg="#2196F3", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        frm_pools = tk.Frame(left, bg="#f0f0f0"); frm_pools.pack(fill=tk.X, pady=(5, 5))
        tk.Button(frm_pools, text="🗂️ คลังตารางรอจัด (Grid Pool)", command=self.open_grid_pool_gallery, bg="#00BCD4", fg="black", font=("Arial", 9, "bold")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        tk.Button(frm_pools, text="🏆 คลังผลลัพธ์ (Designed)", command=self.open_designed_pool_gallery, bg="#FFC107", fg="black", font=("Arial", 9, "bold")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        tk.Button(frm_manage, text="🧪 Auto Experiment", command=self.open_experiment_setup_window, bg="#673AB7", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        tk.Button(frm_manage, text="🛡️ Robustness Test", command=self.run_robustness_test, bg="#FF5722", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        self.lbl_status = tk.Label(left, text="Waiting...", bg="#f0f0f0", fg="gray", font=("Arial", 10)); self.lbl_status.pack(pady=2)
        self.lbl_accuracy = tk.Label(left, text="", bg="#f0f0f0", fg="black", font=("Arial", 10, "bold")); self.lbl_accuracy.pack(pady=1)

        right = tk.Frame(self.root, bg="white", padx=10, pady=10); right.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)
        self.build_step_panel(right)
        self.canvas = tk.Canvas(right, bg="white"); self.canvas.pack(side=tk.TOP, anchor="center", expand=True)
        self.toggle_runtime()

    # ==========================================================================
    # PHASE I STEP PANEL (shows every LP equation as it is applied)
    # ==========================================================================
    STEP_ICON = {"pending": ("○", "#9E9E9E", "#FFFFFF"), "running": ("▶", "#E65100", "#FFF59D"),
                 "done": ("✔", "#2E7D32", "#FFFFFF"), "failed": ("✘", "#C62828", "#FFCDD2")}

    def build_step_panel(self, parent):
        self.frm_steps = tk.LabelFrame(parent, text="Phase I - LP Steps (Ates & Cavdur)", bg="white",
                                       font=("Arial", 10, "bold"), padx=8, pady=6)
        self.frm_steps.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        self.step_rows = {}
        half = (len(SudokuPaperMILP.STEPS) + 1) // 2
        for n, (key, label) in enumerate(SudokuPaperMILP.STEPS):
            row = tk.Frame(self.frm_steps, bg="white")
            row.grid(row=n % half, column=n // half, sticky="w", padx=(0, 14), pady=1)
            ic = tk.Label(row, text="○", width=2, bg="white", fg="#9E9E9E", font=("Arial", 11, "bold"))
            ic.pack(side=tk.LEFT)
            tx = tk.Label(row, text=label, anchor="w", justify=tk.LEFT, bg="white", fg="#555", font=("Consolas", 9))
            tx.pack(side=tk.LEFT, fill=tk.X)
            self.step_rows[key] = (ic, tx, row)
        self.lbl_step_progress = tk.Label(self.frm_steps, text="", bg="white", fg="#1565C0", font=("Arial", 9, "bold"))
        self.lbl_step_progress.grid(row=half, column=0, sticky="w", pady=(6, 0))
        self.lbl_step_detail = tk.Label(self.frm_steps, text="", bg="white", fg="#555", wraplength=330,
                                        justify=tk.LEFT, anchor="w", font=("Arial", 9))
        self.lbl_step_detail.grid(row=half, column=1, sticky="w", pady=(6, 0))

    def reset_step_panel(self):
        for key, (ic, tx, row) in self.step_rows.items():
            sym, fg, bg = self.STEP_ICON["pending"]
            ic.config(text=sym, fg=fg, bg="white"); tx.config(fg="#555", bg="white", font=("Consolas", 9)); row.config(bg="white")
        self.lbl_step_progress.config(text=""); self.lbl_step_detail.config(text="")
        self.p1_view_grid = None

    def set_step_state(self, key, state):
        if key not in self.step_rows: return
        ic, tx, row = self.step_rows[key]
        sym, fg, bg = self.STEP_ICON[state]
        ic.config(text=sym, fg=fg, bg=bg); row.config(bg=bg)
        tx.config(fg=fg if state != "running" else "#000", bg=bg,
                  font=("Consolas", 9, "bold") if state == "running" else ("Consolas", 9))
        keys = [k for k, _ in SudokuPaperMILP.STEPS]
        done = sum(1 for k in keys if self.step_rows[k][0].cget("text") == "✔")
        self.lbl_step_progress.config(text=f"Progress: {done}/{len(keys)} steps")

    def draw_phase1_highlight(self, kind, idx):
        """Redraw the grid and shade the cells that the current LP constraint covers."""
        size, sub = GameConfig.SIZE, GameConfig.SUB_SIZE
        view = self.p1_view_grid if self.p1_view_grid is not None else np.zeros((size, size), dtype=int)
        self.draw_grid(view)
        cells = []
        if kind == "row": cells = [(idx, c) for c in range(size)]
        elif kind == "col": cells = [(r, idx) for r in range(size)]
        elif kind == "box":
            p, q = idx; cells = [(p * sub + a, q * sub + b) for a in range(sub) for b in range(sub)]
        elif kind == "all": cells = [(r, c) for r in range(size) for c in range(size)]
        cell_s = 650 // size; margin = 10
        for r, c in cells:
            x, y = margin + c * cell_s, margin + r * cell_s
            self.canvas.create_rectangle(x, y, x + cell_s, y + cell_s, fill="#FFF59D" if kind != "all" else "#E1F5FE",
                                         outline="", tags="hl")
        self.canvas.tag_lower("hl")

    def pop_up_solution_from_grid(self, grid, title="Solution"):
        if grid is None: return
        top = tk.Toplevel(self.root); top.title(title)
        text = tk.Text(top, width=30, height=15, font=("Consolas", 18))
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        s = ""
        for r in range(GameConfig.SIZE):
            if r > 0 and r % GameConfig.SUB_SIZE == 0: s += "\n"
            for c in range(GameConfig.SIZE):
                if c > 0 and c % GameConfig.SUB_SIZE == 0: s += "  "
                s += f"{grid[r][c]} "
            s += "\n"
        text.insert(tk.END, s); text.config(state="disabled")

    def open_grid_pool_gallery(self):
        if not self.grid_pool:
            messagebox.showinfo("Grid Pool", "คลังตารางว่างเปล่า กรุณารัน Phase 1-3 เพื่อสร้างตารางก่อน")
            return
            
        win = tk.Toplevel(self.root)
        win.title(f"Grid Pool Gallery ({len(self.grid_pool)} Grids)")
        win.geometry("950x650")
        
        canvas = tk.Canvas(win, bg="#eceff1")
        scrollbar = ttk.Scrollbar(win, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#eceff1")
        
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        col, row = 0, 0
        for grid_id, data in self.grid_pool.items():
            card = tk.Frame(scrollable_frame, bg="white", bd=2, relief="groove", padx=10, pady=10)
            card.grid(row=row, column=col, padx=15, pady=15)
            
            tk.Label(card, text=grid_id, font=("Arial", 11, "bold"), bg="white", fg="#333").pack(pady=(0, 5))
            
            cv = tk.Canvas(card, width=200, height=200, bg="white")
            cv.pack()
            
            grid_data = data['fixed']
            cell = 200 // 9
            for r in range(9):
                for c in range(9):
                    val = grid_data[r][c]
                    if val != 0:
                        cv.create_text(c*cell + cell/2, r*cell + cell/2, text=str(val), font=("Arial", 9, "bold"))
            for i in range(10): 
                w = 2 if i % 3 == 0 else 1
                cv.create_line(i*cell, 0, i*cell, 200, width=w, fill="#999")
                cv.create_line(0, i*cell, 200, i*cell, width=w, fill="#999")
                
            frm_btns = tk.Frame(card, bg="white")
            frm_btns.pack(fill=tk.X, pady=(10, 0))
            
            tk.Button(frm_btns, text="👁️ ดูเฉลย", command=lambda g=data['full'], t=grid_id: self.pop_up_solution_from_grid(g, f"Solution: {t}"), bg="#607D8B", fg="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))
            tk.Button(frm_btns, text="⚙️ จัดกติกา (Phase IV)", command=lambda g_id=grid_id: self.run_ga_from_gallery(g_id, win), bg="#4CAF50", fg="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))
            
            col += 1
            if col > 3:
                col = 0
                row += 1

    def run_ga_from_gallery(self, grid_id, window):
        window.destroy()
        selected_grid = self.grid_pool[grid_id]
        self.fixed_grid = selected_grid['fixed'].copy()
        self.full_solution = selected_grid['full'].copy()
        self.draw_grid(self.fixed_grid)
        self.lbl_status.config(text=f"Selected Grid {grid_id} for Phase IV. Applying parameters...", fg="blue")
        
        self.current_step = 4
        self.update_step_ui()
        self.execute_phase_4()

    def open_designed_pool_gallery(self):
        if not self.designed_pool:
            messagebox.showinfo("Designed Pool", "คลังผลลัพธ์ว่างเปล่า กรุณานำตารางไปจัดกติกาด้วย GA ก่อน")
            return
            
        win = tk.Toplevel(self.root)
        win.title(f"Designed Grids Gallery ({len(self.designed_pool)} Puzzles)")
        win.geometry("700x450")
        
        frm_list = tk.Frame(win); frm_list.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        listbox = tk.Listbox(frm_list, width=25, font=("Arial", 11))
        listbox.pack(side=tk.LEFT, fill=tk.Y)
        
        for d_id in self.designed_pool.keys():
            listbox.insert(tk.END, d_id)
            
        frm_info = tk.Frame(win, padx=20, pady=10); frm_info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        lbl_info = tk.Label(frm_info, text="เลือกตารางเพื่อดูข้อมูล", font=("Arial", 12), justify=tk.LEFT)
        lbl_info.pack(anchor="nw", pady=(0, 15))
        
        frm_act = tk.Frame(frm_info)
        
        def on_select(evt):
            if not listbox.curselection(): return
            sel_id = listbox.get(listbox.curselection())
            data = self.designed_pool[sel_id]
            
            cages, thermos, modulos = data['constraints']
            info = f"รหัส: {sel_id}\n\n"
            info += f"Algorithm: {data.get('algo', 'GA')}\n"
            info += f"Fitness Score: {data['score']:.4f}\n"
            info += f"Generations Used: {data['gens']}\n\n"
            info += f"กติกาพิเศษที่ติดตั้ง:\n"
            info += f"- Cages: {len(cages)} กรอบ\n"
            info += f"- Thermos: {len(thermos)} เส้น\n"
            info += f"- Modulos: {len(modulos)} จุด\n"
            lbl_info.config(text=info)
            
            self.cages, self.thermos, self.modulos = cages, thermos, modulos
            self.fixed_grid = data['grid']
            self.full_solution = data['full']
            self.preview_mask = None
            self.draw_grid(self.fixed_grid)
            
            for widget in frm_act.winfo_children(): widget.destroy()
            frm_act.pack(fill=tk.X, pady=10)
            
            tk.Button(frm_act, text="👁️ ดูเฉลย", command=lambda: self.pop_up_solution_from_grid(data['full'], f"Solution: {sel_id}"), bg="#607D8B", fg="white", font=("Arial", 10)).pack(side=tk.LEFT, padx=(0, 10))
            tk.Button(frm_act, text="☁️ ส่งเข้า MongoDB", command=self.send_to_mongodb, bg="#2196F3", fg="white", font=("Arial", 10)).pack(side=tk.LEFT)

        listbox.bind("<<ListboxSelect>>", on_select)

    def open_experiment_setup_window(self):
        if self.full_solution is None:
            messagebox.showerror("Error", "กรุณารัน Phase 1-3 เพื่อสร้าง Full Solution ก่อนทำการทดสอบ")
            return
            
        win = tk.Toplevel(self.root)
        win.title("Auto Experiment Setup")
        win.geometry("450x350")
        win.configure(padx=20, pady=10)
        
        tk.Label(win, text="ระบุค่าที่ต้องการทดสอบ (คั่นด้วยเครื่องหมายลูกน้ำ ',')", font=("Arial", 11, "bold")).pack(pady=(0, 15))
        
        def create_input(parent, label_text, default_val):
            frm = tk.Frame(parent)
            frm.pack(fill=tk.X, pady=5)
            tk.Label(frm, text=label_text, width=15, anchor="e", font=("Arial", 10)).pack(side=tk.LEFT, padx=(0, 10))
            ent = tk.Entry(frm, font=("Arial", 10))
            ent.insert(0, default_val)
            ent.pack(side=tk.LEFT, fill=tk.X, expand=True)
            return ent
            
        self.ent_exp_pop = create_input(win, "Population Size:", "50, 100, 500")
        self.ent_exp_gen = create_input(win, "Generations:", "50, 100, 500")
        self.ent_exp_cx  = create_input(win, "Crossover Prob:", "0.5, 0.75, 1.0")
        self.ent_exp_mut = create_input(win, "Mutation Prob:", "0.1, 0.3, 0.5")
        
        tk.Frame(win, height=1, bg="#ccc").pack(fill=tk.X, pady=10)
        self.ent_exp_rep = create_input(win, "รันซ้ำกี่รอบ/รูปแบบ:", "1") 
        
        def start_experiment():
            try:
                pop_sizes = [int(x.strip()) for x in self.ent_exp_pop.get().split(',')]
                gen_sizes = [int(x.strip()) for x in self.ent_exp_gen.get().split(',')]
                crossovers = [float(x.strip()) for x in self.ent_exp_cx.get().split(',')]
                mutations = [float(x.strip()) for x in self.ent_exp_mut.get().split(',')]
                repeats = int(self.ent_exp_rep.get().strip())
                if repeats < 1: raise ValueError
            except ValueError:
                messagebox.showerror("Error", "กรุณากรอกตัวเลขคั่นด้วยลูกน้ำ (,) ให้ถูกต้อง")
                return
                
            total_runs = len(pop_sizes) * len(gen_sizes) * len(crossovers) * len(mutations) * repeats
            if messagebox.askyesno("Confirm", f"ระบบจะทำการทดสอบทั้งหมด {total_runs} รอบ\nคุณต้องการเริ่มเลยหรือไม่?"):
                win.destroy()
                self.execute_custom_experiment(pop_sizes, gen_sizes, crossovers, mutations, repeats, total_runs)

        tk.Button(win, text="🚀 Start Experiment", bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), command=start_experiment).pack(pady=15, fill=tk.X)

    def execute_custom_experiment(self, pop_sizes, gen_sizes, crossovers, mutations, repeats, total_runs):
        counts = (int(self.spin_cages.get()), int(self.spin_thermos.get()), int(self.spin_modulos.get()))
        tasks = []
        for p in pop_sizes:
            for g in gen_sizes:
                for cx in crossovers:
                    for mut in mutations:
                        tasks.append({'pop': p, 'gen': g, 'cx': cx, 'mut': mut})
        
        self.btn_stop.config(state="normal")
        self.stop_event.clear()

        def experiment_thread():
            experiment_results = []
            target_grid = self.full_solution.copy()
            grid_str = str(target_grid.tolist())
            grid_hash_id = hashlib.md5(grid_str.encode()).hexdigest()[:8].upper()
            
            self.root.after(0, lambda: self.lbl_status.config(text=f"เริ่มโหมดทดสอบอัตโนมัติ (Grid ID: {grid_hash_id})...", fg="magenta"))
            self.root.after(0, lambda: self.txt_genome_log.delete(1.0, tk.END))
            
            for task_idx, task in enumerate(tasks):
                for rep in range(1, repeats + 1):
                    if self.stop_event.is_set(): break
                    
                    msg = f"Task {task_idx+1}/{len(tasks)} | Pop:{task['pop']} Gen:{task['gen']} CX:{task['cx']} Mut:{task['mut']} (Rep:{rep})"
                    self.root.after(0, lambda m=msg: self.lbl_status.config(text=m, fg="blue"))
                    
                    GameConfig.DESIGN_POP_SIZE = task['pop']
                    GameConfig.DESIGN_GENS = task['gen']
                    GameConfig.DESIGN_CROSSOVER_RATE = task['cx']
                    GameConfig.DESIGN_MUTATION_RATE = task['mut']
                    
                    start_time = time.time()
                    designer = ConstraintDesignerGA(target_grid, counts, size=GameConfig.SIZE, stop_event=self.stop_event)
                    best_ind = designer.search()
                    
                    if self.stop_event.is_set(): break
                    
                    duration = time.time() - start_time
                    current_score = best_ind.fitness.values[0]
                    current_genome = list(best_ind)
                    
                    log_entry = (
                        f"Run {len(experiment_results) + 1} (P:{task['pop']} G:{task['gen']} C:{task['cx']} M:{task['mut']}) "
                        f"Fit: {current_score:.4f} Time: {duration:.2f}s\n"
                    )
                    self.root.after(0, lambda m=log_entry: self.txt_genome_log.insert(tk.END, m))
                    
                    experiment_results.append({
                        "Run_ID": len(experiment_results) + 1,
                        "Grid_Fingerprint": grid_hash_id,
                        "Population": task['pop'],
                        "Generations": task['gen'],
                        "Crossover": task['cx'],
                        "Mutation": task['mut'],
                        "Repeat": rep,
                        "Fitness": current_score,
                        "Time_Sec": round(duration, 2)
                    })

            if experiment_results:
                df = pd.DataFrame(experiment_results)
                file_name = f"GridSearch_Sequential_Grid_{grid_hash_id}.xlsx"
                df.to_excel(file_name, index=False)
                self.temp_best_genome = current_genome
                self.root.after(0, lambda: self.draw_phase4_preview_dots(current_genome))
                self.root.after(0, lambda: messagebox.showinfo("Done", f"บันทึกผลการทดสอบแล้วลงไฟล์:\n{file_name}"))
            
            self.root.after(0, lambda: self.btn_stop.config(state="disabled"))
            self.root.after(0, lambda: self.lbl_status.config(text="ทดสอบเสร็จสิ้น", fg="green"))
            self.root.after(0, lambda: self.btn_next.config(state="normal", text="Instantiate (P5)"))

        threading.Thread(target=experiment_thread, daemon=True).start()

    def run_robustness_test(self):
        try:
            total_runs = int(self.ent_batch_runs.get())
            if total_runs < 1: raise ValueError
        except:
            messagebox.showerror("Error", "กรุณาระบุ 'Batch Runs' ให้มากกว่า 0")
            return
            
        if not messagebox.askyesno("Confirm", f"ระบบจะสร้างโจทย์ใหม่และรัน Phase 1-6 จำนวน {total_runs} รอบ\nต้องการเริ่มหรือไม่?"):
            return
            
        self.update_params_from_gui("GA")
        self.btn_stop.config(state="normal")
        self.stop_event.clear()
        counts = (int(self.spin_cages.get()), int(self.spin_thermos.get()), int(self.spin_modulos.get()))
        
        def robust_thread():
            robust_results = []
            for i in range(1, total_runs + 1):
                if self.stop_event.is_set(): break
                
                p1 = SudokuPaperMILP(GameConfig.SIZE, self.diff_var.get())
                if not p1.generate(): continue
                full_sol = p1.grid.copy()
                fixed_grid = p1.puzzle_grid.copy()
                
                start_time = time.time()
                designer = ConstraintDesignerGA(full_sol, counts, size=GameConfig.SIZE, stop_event=self.stop_event)
                best_ind = designer.search()
                duration = time.time() - start_time
                
                if self.stop_event.is_set(): break
                best_score = best_ind.fitness.values[0]
                
                robust_results.append({
                    "Run_ID": i,
                    "Size": GameConfig.SIZE,
                    "Difficulty": self.diff_var.get(),
                    "Fitness_Score": best_score,
                    "Time_Sec": round(duration, 2)
                })
                
            if robust_results:
                df = pd.DataFrame(robust_results)
                file_name = f"Robustness_Test_{int(time.time())}.xlsx"
                df.to_excel(file_name, index=False)
                self.root.after(0, lambda: messagebox.showinfo("Done", f"บันทึกผล Robustness Test ลงไฟล์:\n{file_name}"))
                
            self.root.after(0, lambda: self.btn_stop.config(state="disabled"))
            self.root.after(0, lambda: self.lbl_status.config(text="Robustness Test เสร็จสิ้น", fg="green"))

        threading.Thread(target=robust_thread, daemon=True).start()

    def toggle_runtime(self):
        state = "normal" if self.var_runtime_enable.get() else "disabled"
        self.ent_dur_h.config(state=state)
        self.ent_dur_m.config(state=state)

    def update_presets(self, event=None):
        size_str = self.size_var.get(); size = int(size_str.split('x')[0])
        GameConfig.SIZE = size; GameConfig.SUB_SIZE = int(math.sqrt(size))
        diff = self.diff_var.get(); scale = size / 9.0
        if diff == "Easy": c, t, m = 10, 3, 3
        elif diff == "Medium": c, t, m = 15, 5, 5
        else: c, t, m = 20, 7, 7
        self.spin_cages.delete(0, "end"); self.spin_cages.insert(0, int(c*scale))
        self.spin_thermos.delete(0, "end"); self.spin_thermos.insert(0, int(t*scale))
        self.spin_modulos.delete(0, "end"); self.spin_modulos.insert(0, int(m*scale))

    def update_step_ui(self):
        self.lbl_step_status.config(text=self.step_descriptions[self.current_step])
        if self.current_step == 0:
            self.btn_back.config(state="disabled"); self.btn_next.config(state="normal", text="Start Phase I"); self.btn_finish.config(state="disabled")
        elif self.current_step >= 6:
            self.btn_next.config(state="disabled", text="Done"); self.btn_finish.config(state="disabled")
        else:
            self.btn_back.config(state="normal"); self.btn_next.config(state="normal", text="Next Step"); self.btn_finish.config(state="normal")
            if self.current_step == 4: self.btn_next.config(text="Instantiate (P5)")
            elif self.current_step == 5: self.btn_next.config(text="Calc Logic (P6)")

    def reset_steps(self):
        self.stop_event.set()
        self.is_running = False
        with self.msg_queue.mutex: self.msg_queue.queue.clear()
        
        self.stop_event.clear() 
        self.grid_pool = {} 
        self.designed_pool = {}
        
        self.btn_stop.config(state="disabled")
        self.btn_pause.config(state="disabled", text="⏸ Pause")
        self.pause_event.set() 
        
        self.current_step = 0
        self.milp_gen_instance = None
        self.fixed_grid = None
        self.full_solution = None
        
        self.cages = []
        self.thermos = []
        self.modulos = {}
        self.temp_best_genome = None
        self.temp_structures = None
        
        self.canvas.delete("all")
        self.reset_step_panel(); self.paper_mask = None
        self.lbl_accuracy.config(text="")
        self.lbl_status.config(text="Reset Complete.")
        self.preview_mask = None
        
        self.update_step_ui()

    def go_back_step(self):
        if self.current_step > 0:
            self.current_step -= 1
            if self.current_step == 0: self.reset_steps()
            elif self.current_step == 1:
                self.fixed_grid = self.full_solution; self.draw_grid(self.full_solution)
                self.lbl_status.config(text="Back to Phase I: Full Solution")
            self.update_step_ui()

    def go_finish(self):
        while self.current_step < 6:
            prev = self.current_step
            self.go_next_step(); self.root.update()
            if self.current_step <= prev: break    # ผู้ใช้ยกเลิก -> หยุด

    def go_next_step(self):
        if self.current_step == 0:
            if not self.update_params_from_gui("GA"): return 
            self.current_step = 1; self.update_step_ui(); self.execute_phase_1()
        elif self.current_step == 1:
            self.current_step = 2; self.update_step_ui(); self.execute_phase_2()
        elif self.current_step == 2:
            self.current_step = 3; self.update_step_ui(); self.execute_phase_3()
        elif self.current_step == 3:
            self.current_step = 4; self.update_step_ui(); self.execute_phase_4()
        elif self.current_step == 4:
            self.current_step = 5; self.update_step_ui(); self.execute_phase_5()
        elif self.current_step == 5:
            self.current_step = 6; self.update_step_ui(); self.execute_phase_6()

    def execute_phase_1(self):
        self.reset_step_panel(); self.full_solution = None; self.fixed_grid = None; self.paper_mask = None
        self.lbl_status.config(text="Phase I: Generating Full Grid + Clue Pattern (MILP)...", fg="blue")
        self.btn_next.config(state="disabled"); self.btn_back.config(state="disabled")
        self.stop_event.clear(); self.pause_event.set(); self.is_running = True
        self.btn_stop.config(state="normal"); self.btn_pause.config(state="normal", text="⏸ Pause")
        threading.Thread(target=self.run_phase1_thread, daemon=True).start()
        self.root.after(100, self.check_queue) 

    def toggle_pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.config(text="▶ Resume", bg="#4CAF50", fg="white")
            self.lbl_status.config(text=f"Phase {self.current_step}: Paused")
        else:
            self.pause_event.set()
            self.btn_pause.config(text="⏸ Pause", bg="#FFC107", fg="black")
            self.lbl_status.config(text=f"Phase {self.current_step}: Resumed...")

    def run_phase1_thread(self):
        try:
            def update_cb(grid): self.msg_queue.put(("PHASE1_UPDATE", grid))
            def status_cb(msg): self.msg_queue.put(("PHASE_STATUS", msg))
            def g_cb(g_grid): self.msg_queue.put(("PHASE1_G", g_grid))
            def step_cb(key, state): self.msg_queue.put(("PHASE1_STEP", key, state))
            def hl_cb(kind, idx):
                self.pause_event.wait()
                self.msg_queue.put(("PHASE1_HL", kind, idx))
            delay_func = lambda: float(self.var_phase1_delay.get())
            gen = SudokuPaperMILP(GameConfig.SIZE, self.diff_var.get(), update_cb, status_cb, g_cb,
                                  step_cb, hl_cb, delay_func, time_limit=GameConfig.EXACT_MAX_TIME_SEC)
            success = gen.generate()
            if success:
                self.full_solution = gen.grid
                self.paper_mask = gen.mask.copy()
                self.fixed_grid = self.full_solution.copy()
                self.msg_queue.put(("PHASE1_FINISH", True, gen.grid))
            else:
                self.msg_queue.put(("PHASE1_FINISH", False, None))
        except Exception as e:
            print(f"Error Phase 1: {e}")
            self.msg_queue.put(("PHASE1_FINISH", False, None))

    def execute_phase_2(self):
        self.lbl_status.config(text="Phase II: Punching Holes (Visualized)...", fg="blue")
        self.btn_next.config(state="disabled"); self.btn_back.config(state="disabled")
        self.stop_event.clear(); self.pause_event.set(); self.is_running = True
        self.btn_stop.config(state="normal"); self.btn_pause.config(state="normal", text="⏸ Pause")
        threading.Thread(target=self.run_phase2_thread, daemon=True).start()
        self.root.after(100, self.check_queue)

    def run_phase2_thread(self):
        try:
            target_mask = self.paper_mask      # y from the combined LP (Eq 9-11, 18)
            if target_mask is None:            # fallback (e.g. restart Phase II): standalone pattern MILP
                milp = SudokuMILPGeneratorPhase2Only(self.full_solution, GameConfig.SIZE, self.diff_var.get())
                if not milp.phase2_create_puzzle(): self.msg_queue.put(("PHASE2_FINISH", False, None)); return
                target_mask = milp.puzzle_mask
            self.msg_queue.put(("PHASE2_PREVIEW", target_mask))
            delay = float(self.var_phase1_delay.get()); time.sleep(max(1.0, delay * 50))
            cells_to_remove = []
            for r in range(GameConfig.SIZE):
                for c in range(GameConfig.SIZE):
                    if target_mask[r][c] == 0: cells_to_remove.append((r, c))
            random.shuffle(cells_to_remove); current_grid = self.full_solution.copy()
            for r, c in cells_to_remove:
                if self.stop_event.is_set(): self.msg_queue.put(("PHASE2_FINISH", False, None)); return
                self.pause_event.wait(); current_grid[r][c] = 0
                self.msg_queue.put(("PHASE2_UPDATE", current_grid.copy()))
                delay = float(self.var_phase1_delay.get())
                if delay > 0: time.sleep(delay)
            self.msg_queue.put(("PHASE2_FINISH", True, current_grid))
        except Exception as e: print(f"Error Phase 2: {e}"); self.msg_queue.put(("PHASE2_FINISH", False, None))

    def execute_phase_3(self):
        self.lbl_status.config(text="Phase III: Checking Uniqueness...", fg="orange")
        self.btn_next.config(state="disabled"); self.btn_back.config(state="disabled")
        self.stop_event.clear(); self.pause_event.set(); self.is_running = True
        self.btn_stop.config(state="normal"); self.btn_pause.config(state="normal", text="⏸ Pause")
        threading.Thread(target=self.run_phase3_thread, daemon=True).start()
        self.root.after(100, self.check_queue)

    def run_phase3_thread(self):
        try:
            def update_cb(grid): self.msg_queue.put(("PHASE3_UPDATE", grid))
            delay_func = lambda: float(self.var_phase1_delay.get())
            solver = VisualizedUniquenessSolver(self.fixed_grid, update_cb, self.stop_event, self.pause_event, delay_func)
            solver.solve()
            is_unique = (len(solver.found_solutions) == 1)
            self.msg_queue.put(("PHASE3_FINISH", is_unique, solver.found_solutions))
        except Exception as e: print(f"Error Phase 3: {e}"); self.msg_queue.put(("PHASE3_FINISH", False, []))

    def show_ambiguity_window(self, solutions):
        win = tk.Toplevel(self.root); win.title("Ambiguity Detected"); win.geometry("800x500")
        tk.Label(win, text="Found 2 possible solutions. Algorithm suggests adding a clue.", font=("Arial", 11), fg="#D32F2F").pack(pady=10)
        frm_grids = tk.Frame(win); frm_grids.pack(expand=True, fill=tk.BOTH)
        cv1 = tk.Canvas(frm_grids, width=300, height=300, bg="white"); cv1.pack(side=tk.LEFT, padx=20)
        self.draw_mini_grid(cv1, solutions[0], solutions[1])
        cv2 = tk.Canvas(frm_grids, width=300, height=300, bg="white"); cv2.pack(side=tk.RIGHT, padx=20)
        self.draw_mini_grid(cv2, solutions[1], solutions[0])
        frm_act = tk.Frame(win); frm_act.pack(pady=15)
        def apply_fix(): win.destroy(); self.auto_fix_ambiguity(solutions[0], solutions[1])
        def restart_phase2(): win.destroy(); self.paper_mask = None; self.current_step = 1; self.go_next_step()
        tk.Button(frm_act, text="🛠️ Fix (Add Clue)", command=apply_fix, bg="#4CAF50", fg="white").pack(side=tk.LEFT, padx=10)
        tk.Button(frm_act, text="🔄 Restart Phase II", command=restart_phase2, bg="#FF9800", fg="white").pack(side=tk.LEFT, padx=10)

    def draw_mini_grid(self, cv, grid, compare_grid):
        sz = 300; cell = sz // 9
        for r in range(9):
            for c in range(9):
                val = grid[r][c]; x, y = c*cell, r*cell; bg = "white"
                if grid[r][c] != compare_grid[r][c]: bg = "#FFCDD2"
                cv.create_rectangle(x, y, x+cell, y+cell, fill=bg)
                cv.create_text(x+cell/2, y+cell/2, text=str(val), font=("Arial", 10))
        for i in range(10): w = 3 if i % 3 == 0 else 1; cv.create_line(i*cell, 0, i*cell, sz, width=w); cv.create_line(0, i*cell, sz, i*cell, width=w)

    def auto_fix_ambiguity(self, sol1, sol2):
        for r in range(GameConfig.SIZE):
            for c in range(GameConfig.SIZE):
                if sol1[r][c] != sol2[r][c]:
                    true_val = self.full_solution[r][c]; self.fixed_grid[r][c] = true_val; self.draw_grid(self.fixed_grid)
                    self.lbl_status.config(text=f"Fixed: Added clue {true_val} at ({r+1},{c+1}).")
                    self.root.after(500, self.execute_phase_3); return

    # ==========================================================================
    # PHASE 4: LAYOUT OPTIMIZATION (Coordinates)
    # ==========================================================================
    def ask_design_algorithm(self):
        """เด้งหน้าต่างให้เลือกอัลกอริทึมของ Phase IV คืนค่า 'GA' / 'PSO' / 'GA+PSO' หรือ None ถ้ายกเลิก"""
        win = tk.Toplevel(self.root)
        win.title("เลือกอัลกอริทึมสำหรับ Phase IV")
        win.transient(self.root)
        win.resizable(False, False)
        win.configure(padx=20, pady=15)
        choice = {"value": None}

        tk.Label(win, text="เลือกวิธีจัดตำแหน่งกติกาพิเศษ", font=("Arial", 12, "bold")).pack(pady=(0, 10))

        options = [
            ("GA", "GA", "#E91E63",
             "Genetic Algorithm\nค้นหาแบบวิวัฒนาการ ทำงานจนครบรุ่นหรือหมดเวลา"),
            ("PSO", "PSO", "#2196F3",
             "Particle Swarm Optimization\nฝูงอนุภาคค้นหาตำแหน่งที่ดีที่สุดร่วมกัน"),
            ("GA+PSO", "GA + PSO", "#4CAF50",
             "เริ่มด้วย GA ถ้าได้คำตอบเดิมซ้ำ "
             f"{GameConfig.HYBRID_STALL_GENS} รุ่นติด จะส่งต่อให้ PSO ทำต่อ"),
        ]

        def pick(v):
            choice["value"] = v
            win.destroy()

        for key, title, color, desc in options:
            frm = tk.Frame(win, bd=1, relief="groove", padx=10, pady=8)
            frm.pack(fill=tk.X, pady=4)
            tk.Button(frm, text=title, width=12, bg=color, fg="white",
                      font=("Arial", 10, "bold"), command=lambda k=key: pick(k)).pack(side=tk.LEFT)
            tk.Label(frm, text=desc, justify=tk.LEFT, wraplength=320, anchor="w").pack(side=tk.LEFT, padx=12)

        tk.Button(win, text="ยกเลิก", command=win.destroy).pack(pady=(8, 0))

        win.wait_visibility()
        win.grab_set()
        self.root.wait_window(win)      # รอจนผู้ใช้เลือกหรือปิดหน้าต่าง
        return choice["value"]

    def execute_phase_4(self):
        try:
            GameConfig.DESIGN_POP_SIZE = int(self.ent_design_pop.get())
            GameConfig.DESIGN_GENS = int(self.ent_design_gens.get())
            GameConfig.DESIGN_CROSSOVER_RATE = float(self.ent_design_cx.get())
            GameConfig.DESIGN_MUTATION_RATE = float(self.ent_design_mut.get())
            GameConfig.DESIGN_MAINTAIN = float(self.ent_maintain.get())

            GameConfig.PSO_SWARM_SIZE = int(self.ent_pso_swarm.get())
            GameConfig.PSO_ITERS = int(self.ent_pso_iters.get())
            GameConfig.PSO_W_MAX = float(self.ent_pso_w.get())
            GameConfig.PSO_C1 = float(self.ent_pso_c1.get())
            GameConfig.PSO_C2 = float(self.ent_pso_c2.get())
            GameConfig.HYBRID_STALL_GENS = int(self.ent_stall.get())
            if GameConfig.PSO_SWARM_SIZE < 2 or GameConfig.HYBRID_STALL_GENS < 1:
                raise ValueError("PSO Swarm ต้อง >= 2 และ Stall Gens ต้อง >= 1")

            w1, w2, w3 = float(self.ent_w1.get()), float(self.ent_w2.get()), float(self.ent_w3.get())
            total_w = w1 + w2 + w3
            if total_w == 0: raise ValueError("ผลรวมของ Weight ต้องไม่เป็น 0")
            GameConfig.WEIGHT_SYMMETRY = w1 / total_w
            GameConfig.WEIGHT_BALANCE = w2 / total_w
            GameConfig.WEIGHT_SPACE = w3 / total_w
            for ent, v in ((self.ent_w1, GameConfig.WEIGHT_SYMMETRY),
                           (self.ent_w2, GameConfig.WEIGHT_BALANCE),
                           (self.ent_w3, GameConfig.WEIGHT_SPACE)):
                ent.delete(0, tk.END); ent.insert(0, f"{v:.2f}")

            if GameConfig.DESIGN_POP_SIZE < max(3, GameConfig.TOURNAMENT_SIZE):
                raise ValueError("Initial Pop ต้อง >= 3")

            if self.var_runtime_enable.get():
                h = int(self.ent_dur_h.get()); m = int(self.ent_dur_m.get()); GameConfig.DESIGN_MAX_DURATION = (h * 3600) + (m * 60)
            else: GameConfig.DESIGN_MAX_DURATION = float('inf')
            counts = (int(self.spin_cages.get()), int(self.spin_thermos.get()), int(self.spin_modulos.get()))
        except Exception as e:
            messagebox.showerror("Error", f"Invalid Input in Evolutionary Options: {e}"); return
        
        if self.full_solution is None: messagebox.showerror("Error", "No grid available. Run Phase 1-3 first."); return

        algo = self.ask_design_algorithm()
        if algo is None:                      # ผู้ใช้ยกเลิก -> ย้อนกลับไปขั้นก่อนหน้า
            self.current_step = 3
            self.update_step_ui()
            self.lbl_status.config(text="ยกเลิกการเลือกอัลกอริทึม", fg="gray")
            return
        GameConfig.DESIGN_ALGO = algo

        self.lbl_status.config(text=f"Phase IV: Optimizing Layout Geometry ({GameConfig.DESIGN_ALGO})...", fg="blue")
        self.btn_next.config(state="disabled")
        
        self.stop_event.clear(); self.is_running = True; self.btn_stop.config(state="normal")
        threading.Thread(target=self.run_design_thread, args=(counts,), daemon=True).start()

    def run_design_thread(self, counts):
        try:
            self.design_data_history = []; self.start_design_time = time.time()
            self.root.after(0, lambda: self._reset_plot_ui())
            
            def handle_design_callback(data):
                if isinstance(data, str): self.root.after(0, lambda: self.lbl_status.config(text=data))
                elif isinstance(data, tuple):
                    gen, score, genome = data[0], data[1], data[2]
                    self.design_data_history.append(score)
                    self.root.after(0, lambda: self.update_plot("Layout Score", self.design_data_history, "orange"))
                    self.msg_queue.put(("PHASE4_PREVIEW_UPDATE", gen, score, genome))
            
            self.current_designer = make_designer(
                GameConfig.DESIGN_ALGO, self.full_solution, counts, GameConfig.SIZE,
                handle_design_callback, self.stop_event)
            best_ind_genome = self.current_designer.search()

            d = self.current_designer
            self.root.after(0, lambda: self.update_plot("S(x) Symmetry", list(d.symmetry_history), "#9C27B0"))
            self.root.after(0, lambda: self.update_plot("B(x) Balance", list(d.balance_history), "#4CAF50"))
            self.root.after(0, lambda: self.update_plot("P(x) No-overlap", list(d.space_history), "#2196F3"))

            self.root.after(0, lambda: self.finish_phase_4_layout(best_ind_genome))

        except Exception as e:
            print(f"THREAD ERROR: {e}")
            self.root.after(0, lambda: messagebox.showerror("Thread Error", f"An error occurred in the design thread:\n{e}"))
            self.is_running = False
            self.root.after(0, lambda: self.btn_stop.config(state="disabled"))
    
    def finish_phase_4_layout(self, genome):
        self.temp_best_genome = genome 
        self.is_running = False
        self.btn_stop.config(state="disabled")
        self.draw_phase4_preview_dots(genome)
        self.lbl_status.config(text="Phase IV Complete: Coordinates Placed. Ready to Instantiate...", fg="blue")
        self.btn_next.config(state="normal", text="Instantiate (P5)")

    # ==========================================================================
    # PHASE 5: INSTANTIATION (Shapes/Paths)
    # ==========================================================================
    def execute_phase_5(self):
        if self.temp_best_genome is None or self.full_solution is None:
            messagebox.showerror("Error", "No layout or solution available."); return

        if self.current_designer is not None:
            self.current_designer.grid = self.full_solution

        self.lbl_status.config(text="Phase V: Determining shapes and paths...", fg="purple")
        cages, thermos, modulos = self.current_designer.decode(self.temp_best_genome)
        self.temp_structures = (cages, thermos, modulos)
        self.draw_phase5_preview_shapes(cages, thermos, modulos)
        
        self.lbl_status.config(text="Phase V Complete: Shapes Instantiated. Ready for Logic...", fg="purple")
        self.btn_next.config(state="normal", text="Calc Logic (P6)")

    # ==========================================================================
    # PHASE 6: LOGIC CALCULATION (Values/Colors)
    # ==========================================================================
    def execute_phase_6(self):
        if not hasattr(self, 'temp_structures') or self.temp_structures is None:
            messagebox.showerror("Error", "No shapes from Phase 5."); return
        
        self.lbl_status.config(text="Phase VI: Calculating Logic and Coloring...", fg="green")
        self.cages, self.thermos, self.modulos = self.temp_structures
        self.draw_grid(self.fixed_grid)
        self.finalize_design_record()

    def finalize_design_record(self):
        self.lbl_status.config(text="Phase VI Complete: Design Finalized.", fg="green")
        self.btn_next.config(state="disabled", text="Done")
        self.is_running = False 
        
        dur = time.time() - self.start_design_time
        final_score = self.design_data_history[-1] if self.design_data_history else 0
        total_gens = len(self.design_data_history)
        initial_clues = np.count_nonzero(self.fixed_grid)
        
        run_data = {
            "Algo": f"Design ({GameConfig.DESIGN_ALGO})", "Size": GameConfig.SIZE, "Config": "Phase 4-6", 
            "Time": dur, "Gens": total_gens, "Penalty": final_score, 
            "Status": "Success", "Accuracy": 100, "Errors": 0, "Parameters": "Design Mode",
            "Init": initial_clues, "Final": initial_clues 
        }
        self.history_data.append(run_data)
        
        tag_name = 'evenrow' if len(self.tree.get_children()) % 2 == 0 else 'oddrow'
        self.tree.insert("", "end", values=(f"Design ({GameConfig.DESIGN_ALGO})", f"{final_score:.2f}", total_gens, f"{dur:.2f}s", initial_clues, initial_clues, "Design Mode"), tags=(tag_name,))
        
        item_id = self.tree.get_children()[-1]
        self.results_store[item_id] = {
            'grid': self.fixed_grid, 
            'constraints': (self.cages, self.thermos, self.modulos),
            'history': list(self.design_data_history), 
            'label': f"Design ({GameConfig.DESIGN_ALGO})"
        }
        self.last_phase5_item_id = item_id 
        self.current_step = 7

        grid_str = str(self.fixed_grid.tolist())
        unique_seed = grid_str + str(time.time())
        design_id = "DSGN-" + hashlib.md5(unique_seed.encode()).hexdigest()[:6].upper()
        
        self.designed_pool[design_id] = {
            'grid': self.fixed_grid.copy(),
            'full': self.full_solution.copy(),
            'constraints': (self.cages, self.thermos, self.modulos),
            'score': final_score,
            'gens': total_gens,
            'algo': GameConfig.DESIGN_ALGO
        }
        messagebox.showinfo("Saved to Designed Pool", f"จัดกติกาสำเร็จ!\nตารางถูกบันทึกไว้ใน Designed Pool รหัส: {design_id}")

    def _reset_plot_ui(self):
        self.ax.clear(); self.ax.set_title("Design Optimization Progress"); self.ax.set_xlabel("Gen/Iter"); self.ax.set_ylabel("Fitness Score")
        self.ax.grid(True, linestyle='--', alpha=0.7); self.plot_lines = {}; self.canvas_plot.draw()

    def log_chromosome_info(self, gen, score, genome):
        if gen == 0:
            self.txt_genome_log.delete(1.0, tk.END)
            n_cages, n_thermos, n_modulos = int(self.spin_cages.get()), int(self.spin_thermos.get()), int(self.spin_modulos.get())
            idx_cage_end = n_cages * 2
            idx_thermo_end = idx_cage_end + (n_thermos * 2)
            idx_modulo_end = idx_thermo_end + (n_modulos * 2)
            
            if GameConfig.DESIGN_ALGO == "PSO":
                algo_params = (
                    f"Swarm Size: {GameConfig.PSO_SWARM_SIZE}\n"
                    f"Max Iter: {GameConfig.PSO_ITERS}\n"
                    f"w: {GameConfig.PSO_W_MAX} -> {GameConfig.PSO_W_MIN}\n"
                    f"c1: {GameConfig.PSO_C1}  c2: {GameConfig.PSO_C2}\n"
                )
            else:
                algo_params = (
                    f"Population Size: {GameConfig.DESIGN_POP_SIZE}\n"
                    f"Max Gens: {GameConfig.DESIGN_GENS}\n"
                    f"Crossover Prob: {GameConfig.DESIGN_CROSSOVER_RATE}\n"
                    f"Mutation Prob: {GameConfig.DESIGN_MUTATION_RATE}\n"
                )
                if GameConfig.DESIGN_ALGO == "GA+PSO":
                    algo_params += (
                        f"Stall Gens -> PSO: {GameConfig.HYBRID_STALL_GENS}\n"
                        f"PSO Swarm: {GameConfig.PSO_SWARM_SIZE}  Iter: {GameConfig.PSO_ITERS}\n"
                    )
            info_text = (
                f"=== {GameConfig.DESIGN_ALGO} PARAMETERS ===\n"
                f"{algo_params}"
                f"Weights: w1={GameConfig.WEIGHT_SYMMETRY:.2f}, w2={GameConfig.WEIGHT_BALANCE:.2f}, w3={GameConfig.WEIGHT_SPACE:.2f}\n"
                f"{'-'*70}\n"
                f"Chromosome Length: {len(genome)}\n"
                f"  • Cages [0:{idx_cage_end}] -> {n_cages} items\n"
                f"  • Thermos [{idx_cage_end}:{idx_thermo_end}] -> {n_thermos} items\n"
                f"  • Modulos [{idx_thermo_end}:{idx_modulo_end}] -> {n_modulos} items\n"
                f"{'-'*70}\n"
            )
            self.txt_genome_log.insert(tk.END, info_text)

        log_text = f"Gen: {gen:03d} | Fit: {score:>7.4f} | Chrom: {genome}\n"
        self.txt_genome_log.insert(tk.END, log_text)
        self.txt_genome_log.see(tk.END)

    def clear_history(self):
        if not self.history_data and not self.tree.get_children(): return
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all run history?"):
            self.history_data = []; self.results_store = {}
            for item in self.tree.get_children(): self.tree.delete(item)
            self.ax.clear(); self.ax.set_title("Optimization Progress"); self.ax.set_xlabel("Generation / Iteration"); self.ax.set_ylabel("Penalty Score"); self.ax.grid(True, linestyle='--', alpha=0.7)
            self.canvas_plot.draw(); self.plot_lines = {}; self.lbl_accuracy.config(text=""); self.lbl_status.config(text="History Cleared.")
            self.txt_genome_log.delete(1.0, tk.END)

    def save_to_excel(self):
        if not self.history_data: messagebox.showwarning("Warning", "No data to save."); return
        file_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")])
        if not file_path: return
        try:
            df = pd.DataFrame(self.history_data)
            cols = ["Algo", "Size", "Config", "Time", "Gens", "Penalty", "Accuracy", "Errors", "Init", "Final", "Parameters"]
            valid_cols = [c for c in cols if c in df.columns]; df = df[valid_cols]
            df.to_excel(file_path, index=False)
            messagebox.showinfo("Success", f"Data saved successfully to:\n{file_path}")
        except Exception as e: messagebox.showerror("Error", f"Failed to save file:\n{str(e)}")

    def send_to_mongodb(self):
        if self.fixed_grid is None or self.full_solution is None:
            messagebox.showwarning("Warning", "ยังไม่มีโจทย์ครับ กรุณารันให้เสร็จ หรือโหลดตารางจากคลังก่อน")
            return
        try:
            client = pymongo.MongoClient("mongodb://127.0.0.1:27017/")
            db = client["sudoku_db"]
            collection = db["puzzles"]

            puzzle_list = self.fixed_grid.tolist()
            solution_list = self.full_solution.tolist()

            formatted_puzzle = [["" if val == 0 else str(val) for val in row] for row in puzzle_list]
            formatted_solution = [[str(val) for val in row] for row in solution_list]

            formatted_cages = []
            for c in getattr(self, 'cages', []):
                formatted_cages.append({
                    "sum": int(c[0]), 
                    "cells": [{"r": int(r), "c": int(col)} for r, col in c[1]], 
                    "color": str(c[2])
                })

            formatted_thermos = []
            for item in getattr(self, 'thermos', []):
                path = item[0] if isinstance(item, tuple) else item
                formatted_thermos.append([{"r": int(r), "c": int(col)} for r, col in path])

            formatted_modulos = []
            if hasattr(self, 'modulos'):
                for (r, c), m in self.modulos.items():
                    formatted_modulos.append({"r": int(r), "c": int(c), "type": "O" if m[1] == 1 else "E"})

            data = {
                "puzzle": formatted_puzzle,
                "solution": formatted_solution,
                "difficulty": self.diff_var.get(),
                "generator": GameConfig.DESIGN_ALGO,
                "size": GameConfig.SIZE,
                "cages": formatted_cages,      
                "thermos": formatted_thermos,  
                "modulos": formatted_modulos   
            }

            collection.insert_one(data)
            messagebox.showinfo("Success", "✅ ส่งโจทย์เข้า DB พร้อมกติกาพิเศษสำเร็จ!")

        except Exception as e:
            messagebox.showerror("Database Error", f"เกิดข้อผิดพลาด:\n{e}")

    def update_params_from_gui(self, algo_type):
        try:
            GameConfig.GA_POP_SIZE = int(self.ent_ga_pop.get())
            GameConfig.GA_GENS = int(self.ent_ga_gen.get())
            GameConfig.GA_MAX_TIME_SEC = int(self.ent_ga_time.get())
            GameConfig.GA_MUTATION_PROB = float(self.ent_ga_pm.get())
            GameConfig.GA_CROSSOVER_PROB = float(self.ent_ga_pc.get())
            GameConfig.GA_ELITE_COUNT = int(self.ent_ga_elite.get())
            GameConfig.EXACT_MAX_TIME_SEC = int(self.ent_ex_time.get())

            if algo_type == "GA": self.current_run_params = f"Pop:{GameConfig.GA_POP_SIZE}, Mut:{GameConfig.GA_MUTATION_PROB}, Cross:{GameConfig.GA_CROSSOVER_PROB}"
            elif algo_type == "Exact": self.current_run_params = f"MaxTime:{GameConfig.EXACT_MAX_TIME_SEC}"
            else: self.current_run_params = "N/A"
        except ValueError: messagebox.showerror("Error", "Invalid Parameter Input"); return False
        return True

    def calculate_metrics(self, grid_to_check):
        if self.full_solution is None: return 0, 0.0
        errors = 0; total_cells = GameConfig.SIZE * GameConfig.SIZE
        for r in range(GameConfig.SIZE):
            for c in range(GameConfig.SIZE):
                if grid_to_check[r][c] != self.full_solution[r][c]: errors += 1
        accuracy = ((total_cells - errors) / total_cells) * 100.0
        return errors, accuracy

    # ==========================================================================
    # ENHANCED DRAWING FUNCTIONS (MATCHING REFERENCE IMAGE)
    # ==========================================================================
    def draw_grid(self, grid_to_show):
        """
        วาดตาราง Sudoku พร้อมกติกาพิเศษให้สวยงามตรงตามรูปตัวอย่าง
        - Cages: กรอบเส้นประสีพร้อมตัวเลขผลรวมที่มุมซ้ายบน
        - Thermos: เส้นหลอดสีพาสเทลหนาพร้อมวงกลมสัญลักษณ์เริ่มต้น
        - Modulos (O/E): วงกลมสัญลักษณ์มุมขวาบนของช่อง
        """
        self.canvas.delete("all")
        size = GameConfig.SIZE; sub_size = GameConfig.SUB_SIZE
        screen_size = 650; cell_s = screen_size // size; margin = 10
        width = cell_s * size + 2 * margin; self.canvas.config(width=width, height=width)
        
        # 1. วาดพื้นหลังช่องโหว่ (ถ้ามี)
        if self.preview_mask is not None:
            for r in range(size):
                for c in range(size):
                    if self.preview_mask[r][c] == 0: 
                        x, y = margin + c * cell_s, margin + r * cell_s
                        self.canvas.create_rectangle(x, y, x+cell_s, y+cell_s, fill="#FFEBEE", outline="")

        # 2. วาด Thermos (หลอดวัดอุณหภูมิสีพาสเทล)
        for item in self.thermos:
            if isinstance(item, tuple):
                path, col = item[0], item[1]
            else:
                path, col = item, "#90CAF9"
                
            pts = []
            for r, c in path:
                pts.extend([margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2])
            
            if len(pts) >= 4:
                self.canvas.create_line(pts, fill=col, width=max(4, cell_s // 3.5), capstyle=tk.ROUND, joinstyle=tk.ROUND)
                r0, c0 = path[0]
                bx, by = margin + c0 * cell_s + cell_s / 2, margin + r0 * cell_s + cell_s / 2
                br = cell_s // 3.2
                self.canvas.create_oval(bx - br, by - br, bx + br, by + br, fill=col, outline=col)

        # 3. วาด Cages (เส้นประสี + ตัวเลขผลรวมมุมซ้ายบน)
        for t, path, col in self.cages:
            for r, c in path:
                x, y = margin + c * cell_s, margin + r * cell_s
                self.canvas.create_rectangle(x + 3, y + 3, x + cell_s - 3, y + cell_s - 3, outline=col, width=2, dash=(3, 2))
            
            if path:
                path_sorted = sorted(path, key=lambda p: (p[0], p[1]))
                r0, c0 = path_sorted[0]
                x0, y0 = margin + c0 * cell_s + 4, margin + r0 * cell_s + 2
                font_sz = max(7, int(cell_s / 4.2))
                self.canvas.create_text(x0, y0, text=str(t), anchor="nw", font=("Arial", font_sz, "bold"), fill=col)

        # 4. วาด Modulos (O / E มุมขวาบน)
        for (r, c), (div, rem) in self.modulos.items():
            x, y = margin + c * cell_s, margin + r * cell_s
            rad = max(6, cell_s // 6)
            cx, cy = x + cell_s - rad - 3, y + rad + 3
            self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill="#FFFFFF", outline="#757575", width=1.5)
            txt = "O" if rem == 1 else "E" 
            self.canvas.create_text(cx, cy, text=txt, font=("Arial", max(6, int(rad)), "bold"), fill="#424242")

        # 5. วาดเส้นตาราง (Grid Lines)
        for i in range(size + 1):
            p = margin + i * cell_s; w = 3 if i % sub_size == 0 else 1
            line_color = "black" if i % sub_size == 0 else "#B0BEC5"
            self.canvas.create_line(p, margin, p, margin+size*cell_s, width=w, fill=line_color)
            self.canvas.create_line(margin, p, margin+size*cell_s, p, width=w, fill=line_color)

        # 6. วาดตัวเลข (Clues = สีดำหนา / Solved = สีน้ำเงิน)
        for r in range(size):
            for c in range(size):
                val = grid_to_show[r][c]
                if val != 0:
                    is_clue = (self.fixed_grid is not None and self.fixed_grid[r][c] != 0)
                    if is_clue:
                        weight = "bold"
                        color = "black"
                    else:
                        weight = "normal"
                        if self.full_solution is not None and self.full_solution[r][c] != 0:
                            color = "#0D47A1" if val == self.full_solution[r][c] else "#D32F2F"
                        else: color = "#0D47A1"
                    
                    self.canvas.create_text(margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2,
                                            text=str(val), font=("Arial", max(10, int(cell_s/1.8)), weight), fill=color)

    def draw_phase4_preview_dots(self, genome):
        self.canvas.delete("all")
        size = GameConfig.SIZE; sub_size = GameConfig.SUB_SIZE
        screen_size = 650; cell_s = screen_size // size; margin = 10
        width = cell_s * size + 2 * margin; self.canvas.config(width=width, height=width)

        for i in range(size + 1):
            p = margin + i * cell_s; w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin+size*cell_s, width=w, fill="#ddd")
            self.canvas.create_line(margin, p, margin+size*cell_s, p, width=w, fill="#ddd")

        coords = []
        for i in range(0, len(genome), 2): coords.append((genome[i], genome[i+1]))

        n_cages = int(self.spin_cages.get())
        n_thermos = int(self.spin_thermos.get())
        idx_cage_end = n_cages
        idx_thermo_end = n_cages + n_thermos

        for i in range(0, min(idx_cage_end, len(coords))):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-4, y-4, x+4, y+4, fill="red", outline="red")

        for i in range(idx_cage_end, min(idx_thermo_end, len(coords))):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-4, y-4, x+4, y+4, fill="blue", outline="blue")

        for i in range(idx_thermo_end, len(coords)):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-4, y-4, x+4, y+4, fill="green", outline="green")

        for r in range(size):
            for c in range(size):
                if self.fixed_grid is not None and self.fixed_grid[r][c] != 0:
                    self.canvas.create_text(margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2, 
                                            text=str(self.fixed_grid[r][c]), font=("Arial", max(8, int(cell_s/2)), "normal"), fill="#ccc")

    def draw_phase5_preview_shapes(self, cages_raw, thermos_raw, modulos_raw):
        self.canvas.delete("all")
        size = GameConfig.SIZE; sub_size = GameConfig.SUB_SIZE
        screen_size = 650; cell_s = screen_size // size; margin = 10
        width = cell_s * size + 2 * margin; self.canvas.config(width=width, height=width)

        for i in range(size + 1):
            p = margin + i * cell_s; w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin+size*cell_s, width=w, fill="#ccc")
            self.canvas.create_line(margin, p, margin+size*cell_s, p, width=w, fill="#ccc")

        for _, path, col in cages_raw:
            for r, c in path:
                x, y = margin+c*cell_s, margin+r*cell_s
                self.canvas.create_rectangle(x+3, y+3, x+cell_s-3, y+cell_s-3, outline=col, dash=(3,2), width=2)
        
        for item in thermos_raw:
            path = item[0] if isinstance(item, tuple) else item
            col = item[1] if isinstance(item, tuple) else "#555"
            pts = []
            for r, c in path: pts.extend([margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2])
            self.canvas.create_line(pts, fill=col, width=max(4, cell_s//3.5), capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path:
                r0, c0 = path[0]; bx, by = margin+c0*cell_s+cell_s/2, margin+r0*cell_s+cell_s/2
                br = cell_s//3.2
                self.canvas.create_oval(bx-br, by-br, bx+br, by+br, fill=col, outline=col)

        for (r, c) in modulos_raw.keys():
            x, y = margin + c * cell_s, margin + r * cell_s
            rad = max(6, cell_s // 6)
            self.canvas.create_oval(x+cell_s-rad*2-3, y+3, x+cell_s-3, y+rad*2+3, outline="#555", width=1.5)
        
        for r in range(size):
            for c in range(size):
                if self.fixed_grid is not None and self.fixed_grid[r][c] != 0:
                    self.canvas.create_text(margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2, 
                                            text=str(self.fixed_grid[r][c]), font=("Arial", max(8, int(cell_s/2)), "bold"), fill="black")

    def pop_up_solution(self):
        self.pop_up_solution_from_grid(self.full_solution, f"Solution {GameConfig.SIZE}x{GameConfig.SIZE}")

    def init_batch_run(self, algo_type):
        if self.is_running: return
        try:
            runs = int(self.ent_batch_runs.get())
            if runs < 1: raise ValueError
        except: messagebox.showerror("Error", "Invalid number of runs."); return
        self.batch_total = runs; self.batch_current = 1
        self.ax.clear(); self.ax.set_title("Optimization Progress"); self.ax.set_xlabel("Generation / Iteration"); self.ax.set_ylabel("Penalty Score"); self.ax.grid(True, linestyle='--', alpha=0.7)
        self.plot_lines = {}; self.canvas_plot.draw(); self.start_solver_thread(algo_type)

    def start_solver_thread(self, algo_type):
        if self.is_running and self.batch_current == 1: return 
        if not self.update_params_from_gui(algo_type): return
        self.is_running = True; self.btn_stop.config(state="normal"); self.stop_event.clear()
        
        solver_toolbox.register("evaluate", eval_sudoku, cages=self.cages, thermos=self.thermos, modulos=self.modulos)
        solver_toolbox.register("mate", cxUniformRowSwap)
        solver_toolbox.register("select", tools.selTournament, tournsize=GameConfig.GA_TOURNAMENT_SIZE)

        status_text = f"Running {algo_type} (Run {self.batch_current}/{self.batch_total})..."
        self.lbl_status.config(text=status_text, fg="blue"); self.lbl_accuracy.config(text="")
        self.start_time = time.time(); self.history = []
        self.solve_thread = threading.Thread(target=self.run_solver_logic, args=(algo_type,), daemon=True)
        self.solve_thread.start(); self.root.after(100, self.check_queue)

    def stop_solver(self):
        if self.is_running: 
            self.stop_event.set()
            if not self.pause_event.is_set(): self.pause_event.set()
            self.lbl_status.config(text="Stopping...", fg="red")

    def check_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait(); msg_type = msg[0]
                if msg_type == "UPDATE":
                    _, gen, pen, grid = msg; errs, acc = self.calculate_metrics(grid)
                    self.lbl_status.config(text=f"Run {self.batch_current}/{self.batch_total} | Gen: {gen} | Pen: {pen:.0f}")
                    self.lbl_accuracy.config(text=f"Errors: {errs} | Accuracy: {acc:.2f}%", fg="red" if errs > 0 else "green")
                    if len(self.history) == 0 or pen != self.history[-1]:
                        self.history.append(pen); plot_label = f"{self.current_algo} #{self.batch_current}"
                        self.update_plot(plot_label, self.history, self.current_color)
                    if gen % 2 == 0: self.draw_grid(grid)
                elif msg_type == "FINISH":
                    _, status, final_grid, pen, gens, dur = msg; self.finalize_run(self.current_algo, status, final_grid, pen, gens, dur); return
                
                elif msg_type == "PHASE1_UPDATE":
                    if self.current_step == 1: self.p1_view_grid = msg[1]; self.draw_grid(msg[1])
                elif msg_type == "PHASE1_G":
                    self.p1_view_grid = msg[1]; self.fixed_grid = msg[1].copy()    # G shown as bold black clues
                    self.draw_grid(msg[1])
                    self.lbl_step_detail.config(text=f"Set G: {int(np.count_nonzero(msg[1]))} random cells fixed (Eq 5)")
                elif msg_type == "PHASE1_STEP":
                    self.set_step_state(msg[1], msg[2])
                elif msg_type == "PHASE1_HL":
                    if self.current_step == 1: self.draw_phase1_highlight(msg[1], msg[2])
                elif msg_type == "PHASE2_UPDATE":
                    if self.current_step == 2: self.draw_grid(msg[1])
                elif msg_type == "PHASE3_UPDATE":
                    if self.current_step == 3: self.draw_grid(msg[1])
                elif msg_type == "PHASE4_PREVIEW_UPDATE":
                    if self.current_step == 4:
                        gen, score, genome = msg[1], msg[2], msg[3]
                        self.log_chromosome_info(gen, score, genome)
                        self.draw_phase4_preview_dots(genome)
                
                elif msg_type == "PHASE_STATUS":
                    self.lbl_status.config(text=msg[1], fg="magenta")
                    if self.current_step == 1: self.lbl_step_detail.config(text=msg[1])

                elif msg_type == "PHASE2_PREVIEW": 
                    self.preview_mask = msg[1]; self.draw_grid(self.full_solution)
                    self.lbl_status.config(text="MILP Target Calculated. Starting removal...", fg="magenta")
                elif msg_type == "PHASE1_FINISH":
                    success, grid = msg[1], msg[2]; self.is_running = False
                    self.btn_stop.config(state="disabled"); self.btn_pause.config(state="disabled", text="⏸ Pause")
                    if success:
                        self.full_solution = grid; self.fixed_grid = grid; self.draw_grid(grid)
                        self.lbl_status.config(text="Phase I Complete: Full Grid Generated.", fg="green")
                        self.btn_next.config(state="normal"); self.btn_back.config(state="normal")
                    else:
                        self.lbl_status.config(text="Phase I Stopped or Failed.", fg="red")
                        self.btn_next.config(state="normal"); self.btn_back.config(state="normal")
                    return
                elif msg_type == "PHASE2_FINISH":
                    success, grid = msg[1], msg[2]; self.is_running = False
                    self.btn_stop.config(state="disabled"); self.btn_pause.config(state="disabled", text="⏸ Pause")
                    self.preview_mask = None 
                    if success:
                        self.fixed_grid = grid; GameConfig.CURRENT_FIXED = grid; self.draw_grid(grid)
                        self.lbl_status.config(text="Phase II Complete: Holes Punched.", fg="green")
                        self.btn_next.config(state="normal"); self.btn_back.config(state="normal")
                    else:
                        self.lbl_status.config(text="Phase II Stopped or Failed.", fg="red")
                        self.btn_next.config(state="normal"); self.btn_back.config(state="normal")
                    return
                elif msg_type == "PHASE3_FINISH":
                    is_unique, solutions = msg[1], msg[2]
                    self.is_running = False
                    self.btn_stop.config(state="disabled"); self.btn_pause.config(state="disabled", text="⏸ Pause")
                    if is_unique:
                        self.draw_grid(self.fixed_grid) 
                        grid_str = str(self.fixed_grid.tolist())
                        grid_id = "GRID-" + hashlib.md5(grid_str.encode()).hexdigest()[:6].upper()
                        
                        self.grid_pool[grid_id] = {
                            'fixed': self.fixed_grid.copy(),
                            'full': self.full_solution.copy()
                        }
                        self.lbl_status.config(text=f"Phase III Pass: Unique! Saved as [{grid_id}]", fg="green")
                        self.current_step = 3; self.update_step_ui() 
                        self.btn_next.config(state="normal"); self.btn_back.config(state="normal")
                    else:
                        self.lbl_status.config(text=f"Phase III Alert: Ambiguous ({len(solutions)} solutions).", fg="red")
                        if len(solutions) >= 2: self.show_ambiguity_window(solutions)
                    return

        except queue.Empty: pass
        if self.is_running: self.root.after(100, self.check_queue)

    def run_solver_logic(self, algo_type):
        self.current_algo = algo_type; self.current_color = "purple" if algo_type == "Exact" else "red"
        
        if algo_type == "Exact":
            solver = BacktrackingSolver(self.fixed_grid, self.cages, self.thermos, self.modulos, time_limit=GameConfig.EXACT_MAX_TIME_SEC, stop_event=self.stop_event)
            success = solver.solve(); dur = time.time() - self.start_time
            status = "Success" if success else ("Stopped" if self.stop_event.is_set() else ("Timeout" if solver.timed_out else "Impossible"))
            pen = 0 if success else -1; self.msg_queue.put(("FINISH", status, solver.grid, pen, 0, dur)); return

        limit = GameConfig.GA_MAX_TIME_SEC
        max_gens = GameConfig.GA_GENS

        pop = solver_toolbox.population(n=GameConfig.GA_POP_SIZE)
        fits = list(map(solver_toolbox.evaluate, pop))
        for ind, fit in zip(pop, fits): ind.fitness.values = fit
        gen = 0
        while not self.stop_event.is_set():
            if time.time() - self.start_time > limit:
                   best_curr = min(pop, key=lambda x: x.fitness.values[0])
                   self.msg_queue.put(("FINISH", "Timeout (Time)", np.array(best_curr).reshape((GameConfig.SIZE, GameConfig.SIZE)), best_curr.fitness.values[0], gen, limit)); return

            pop.sort(key=lambda x: x.fitness.values[0])
            elites = [solver_toolbox.clone(ind) for ind in pop[:GameConfig.GA_ELITE_COUNT]]
            offspring = list(map(solver_toolbox.clone, solver_toolbox.select(pop, len(pop) - GameConfig.GA_ELITE_COUNT)))
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < GameConfig.GA_CROSSOVER_PROB: solver_toolbox.mate(child1, child2); del child1.fitness.values, child2.fitness.values
            for mutant in offspring:
                if random.random() < GameConfig.GA_MUTATION_PROB: solver_toolbox.mutate(mutant, indpb=0.2); del mutant.fitness.values
            
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            for ind, fit in zip(invalid_ind, map(solver_toolbox.evaluate, invalid_ind)): ind.fitness.values = fit
            pop[:] = elites + offspring
            best_ind = min(pop, key=lambda x: x.fitness.values[0]); best_pen = best_ind.fitness.values[0]
            grid_display = np.array(best_ind).reshape((GameConfig.SIZE, GameConfig.SIZE))
            self.msg_queue.put(("UPDATE", gen, best_pen, grid_display))
            
            if best_pen == 0: self.msg_queue.put(("FINISH", "Success", grid_display, 0, gen, time.time() - self.start_time)); return
            if gen >= max_gens: self.msg_queue.put(("FINISH", "MaxGen", grid_display, best_pen, gen, time.time() - self.start_time)); return
            gen += 1
            
        self.msg_queue.put(("FINISH", "Stopped", grid_display, best_pen, gen, time.time() - self.start_time))

    def finalize_run(self, label, status, final_grid, penalty, gens, dur):
        self.is_running = False
        color = "red"
        self.draw_grid(final_grid); self.update_plot(f"{label} #{self.batch_current}", self.history, color)
        errs, acc = self.calculate_metrics(final_grid); self.lbl_accuracy.config(text=f"Final: {errs} Errors | Accuracy: {acc:.2f}%", fg="black")
        
        config_str = f"{GameConfig.SIZE}x{GameConfig.SIZE} | {self.diff_var.get()}"
        run_data = {
            "Algo": f"{label} #{self.batch_current}", "Size": GameConfig.SIZE, "Config": config_str,
            "Time": dur, "Gens": gens, "Penalty": penalty, "Status": status, "Accuracy": acc, "Errors": errs, 
            "Init": "-", "Final": "-", "Parameters": self.current_run_params 
        }
        self.history_data.append(run_data)
        
        tag_name = 'evenrow' if len(self.tree.get_children()) % 2 == 0 else 'oddrow'
        self.tree.insert("", "end", values=(f"{label} #{self.batch_current}", int(penalty), gens, f"{dur:.2f}s", "-", "-", self.current_run_params), tags=(tag_name,))
        item_id = self.tree.get_children()[-1]
        
        self.results_store[item_id] = {
            'grid': final_grid, 
            'constraints': (self.cages, self.thermos, self.modulos),
            'history': list(self.history), 
            'label': label
        }

        if self.batch_current < self.batch_total and not self.stop_event.is_set():
            self.batch_current += 1; self.root.after(500, lambda: self.start_solver_thread(self.current_algo))
        else: self.btn_stop.config(state="disabled"); self.lbl_status.config(text=f"Batch Finished ({self.batch_total} runs).", fg="black")

    def update_plot(self, label, data, color):
        if label not in self.plot_lines:
            style = "-" if self.batch_current % 2 == 0 else "--"
            line, = self.ax.plot([], [], label=label, color=color, linestyle=style, alpha=0.7)
            self.plot_lines[label] = line; self.ax.legend(loc="upper right", fontsize="small") 
        self.plot_lines[label].set_data(range(len(data)), data); self.ax.relim(); self.ax.autoscale_view(); self.canvas_plot.draw()
        
    def on_result_select(self, event):
        selected = self.tree.selection()
        if selected:
            item_id = selected[0]
            if item_id in self.results_store:
                data = self.results_store[item_id]
                if 'constraints' in data: self.cages, self.thermos, self.modulos = data['constraints']
                if 'grid' in data: self.draw_grid(data['grid'])
                
                if 'history' in data:
                    history = data['history']
                    label = data.get('label', 'Result')
                    self.ax.clear()
                    self.ax.set_title("Optimization History (Selected Run)")
                    self.ax.set_xlabel("Generation / Iteration"); self.ax.set_ylabel("Fitness Score")
                    self.ax.grid(True, linestyle='--', alpha=0.7)
                    color = "orange" if "Design" in label else "red"
                    self.ax.plot(range(len(history)), history, label=label, color=color)
                    self.ax.legend(loc="upper right", fontsize="small")
                    self.canvas_plot.draw()

if __name__ == "__main__":
    root = tk.Tk(); app = ResearchSudokuApp(root); root.mainloop()