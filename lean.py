# This program by CPE66-001 Of KASETSART UNIVERSITY SAKONNAKHON PROVINCE CAMPUS
# Generating Sudoku Puzzles via Linear Programming and Optimizing Special Rules Placement Using a Genetic Algorithm

import random
import math
import time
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
    DESIGN_ALGO = "GA"              
    DESIGN_POP_SIZE = 50            
    DESIGN_GENS = 100               
    DESIGN_CROSSOVER_RATE = 0.8     
    DESIGN_MUTATION_RATE = 0.2      
    
    DESIGN_MAX_STAGNANT = 50        
    DESIGN_INITIAL_BOOST = 2.0      
    DESIGN_MAINTAIN = 0.05          
    DESIGN_INBREEDING = 0.75        
    DESIGN_MAX_DURATION = 999999        

# ==============================================================================
# 2. GENERATORS (MILP & BACKTRACKING)
# ==============================================================================

class SudokuMILPGeneratorPhase1:
    """
    Phase 1: Generate Full Sudoku Grid
    Eq.(1) Row Constraints
    Eq.(2) Column Constraints
    Eq.(3) Sub-grid Constraints
    Eq.(4) Cell Constraints
    Eq.(5) Random Seed Constraints
    """

    def __init__(self, size,
                 update_callback=None,
                 status_callback=None,
                 seed_count=5):

        self.size = size
        self.sub_size = int(math.sqrt(size))
        self.grid = np.zeros((size, size), dtype=int)

        self.update_callback = update_callback
        self.status_callback = status_callback

        self.seed_count = seed_count

    def generate(self):

        if self.status_callback:
            self.status_callback(
                "MILP: Initializing Variables..."
            )

        prob = pulp.LpProblem(
            "Sudoku_Full_Grid_Gen_Phase1",
            pulp.LpMinimize
        )

        rows = range(self.size)
        cols = range(self.size)
        vals = range(1, self.size + 1)

        # x[r][c][v]
        x = pulp.LpVariable.dicts(
            "x",
            (rows, cols, vals),
            cat=pulp.LpBinary
        )

        # -------------------------------------------------
        # Eq.(4)
        # Each cell contains exactly one value
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Applying Eq(4) Cell Constraints..."
            )

        for r in rows:
            for c in cols:
                prob += (
                    pulp.lpSum(
                        x[r][c][v]
                        for v in vals
                    ) == 1
                )

        # -------------------------------------------------
        # Eq.(1)
        # Row constraints
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Applying Eq(1) Row Constraints..."
            )

        for r in rows:
            for v in vals:
                prob += (
                    pulp.lpSum(
                        x[r][c][v]
                        for c in cols
                    ) == 1
                )

        # -------------------------------------------------
        # Eq.(2)
        # Column constraints
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Applying Eq(2) Column Constraints..."
            )

        for c in cols:
            for v in vals:
                prob += (
                    pulp.lpSum(
                        x[r][c][v]
                        for r in rows
                    ) == 1
                )

        # -------------------------------------------------
        # Eq.(3)
        # Sub-grid constraints
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Applying Eq(3) Sub-grid Constraints..."
            )

        for r_box in range(
                0,
                self.size,
                self.sub_size):

            for c_box in range(
                    0,
                    self.size,
                    self.sub_size):

                for v in vals:

                    prob += (
                        pulp.lpSum(
                            x[r_box + i][c_box + j][v]
                            for i in range(self.sub_size)
                            for j in range(self.sub_size)
                        ) == 1
                    )

        # -------------------------------------------------
        # Eq.(5)
        # Random givens / seeds
        # x[i,j,k] = 1
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Applying Eq(5) Random Seeds..."
            )

        seeds = {}

        attempts = 0

        while (
            len(seeds) < self.seed_count
            and attempts < 1000
        ):

            attempts += 1

            r = random.randrange(self.size)
            c = random.randrange(self.size)
            v = random.randrange(
                1,
                self.size + 1
            )

            if (r, c) in seeds:
                continue

            valid = True

            for (rr, cc), vv in seeds.items():

                # same row
                if rr == r and vv == v:
                    valid = False

                # same column
                if cc == c and vv == v:
                    valid = False

                # same box
                if (
                    rr // self.sub_size ==
                    r // self.sub_size
                    and
                    cc // self.sub_size ==
                    c // self.sub_size
                    and
                    vv == v
                ):
                    valid = False

            if not valid:
                continue

            seeds[(r, c)] = v

            # Eq.(5)
            prob += x[r][c][v] == 1

        # =========================================================
        # นำตัวเลข Eq.5 ไปแสดงผลบน GUI และบันทึกลง Log
        # =========================================================
        if self.status_callback and seeds:
            seed_info = ", ".join([f"(R{r+1}, C{c+1})={v}" for (r, c), v in seeds.items()])
            self.status_callback(f"LOG_EQ5:สุ่มตัวเลข Eq.5 -> {seed_info}")

        # 1. สร้างตารางจำลองที่มีเฉพาะเลขที่สุ่มได้
        temp_grid = np.zeros((self.size, self.size), dtype=int)
        for (r, c), v in seeds.items():
            temp_grid[r][c] = v

        # 2. ส่งตารางจำลองไปอัปเดตหน้า GUI
        if self.update_callback:
            self.update_callback(temp_grid.copy())

        # 3. หน่วงเวลา 1.5 วินาทีเพื่อให้ผู้ใช้มองเห็นบนกระดานก่อน 
        time.sleep(1.5)
        # =========================================================

        # -------------------------------------------------
        # Feasibility Objective
        # -------------------------------------------------
        prob += 0

        # -------------------------------------------------
        # Solve
        # -------------------------------------------------
        if self.status_callback:
            self.status_callback(
                "MILP: Solver Running..."
            )

        prob.solve(
            pulp.PULP_CBC_CMD(msg=False)
        )

        # -------------------------------------------------
        # Extract Solution
        # -------------------------------------------------
        if pulp.LpStatus[prob.status] == "Optimal":

            if self.status_callback:
                self.status_callback(
                    "MILP: Full Grid Generated."
                )

            for r in rows:
                for c in cols:
                    for v in vals:

                        if pulp.value(
                                x[r][c][v]
                        ) > 0.5:

                            self.grid[r][c] = v
                            break

            if self.update_callback:
                self.update_callback(
                    self.grid.copy()
                )

            return True

        if self.status_callback:
            self.status_callback(
                "MILP: No Feasible Solution."
            )

        return False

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
        # Uses Equations (9)-(11) and (18) from the paper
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
# 3. DESIGNERS & SOLVERS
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
            [(0,0), (0,1)],         # 2-Horizontal
            [(0,0), (1,0)],         # 2-Vertical
            [(0,0), (0,1), (0,2)],  # 3-Horizontal
            [(0,0), (1,0), (2,0)],  # 3-Vertical
            [(0,0), (0,1), (1,0)],  # L-Shape Small
            [(0,0), (0,1), (1,0), (1,1)] # Square
        ]

    def eval_layout(self, ind):
        """
        คำนวณค่าความเหมาะสม (Fitness Value) ของการวางตำแหน่งกติกาพิเศษ
        ให้อยู่ในช่วง 0.0 - 1.0 ตามสมการ F(x) = w1*S(x) + w2*B(x) + w3*P(x)
        """
        coords = [(ind[i], ind[i+1]) for i in range(0, len(ind), 2)]
        total_rules = len(coords)
        
        if total_rules == 0:
            return (0.0,)

        # 1. P(x): คะแนนการไม่ซ้อนทับกัน (Non-overlapping)
        unique_coords = set(coords)
        P_x = len(unique_coords) / total_rules

        # 2. S(x): คะแนนความสมมาตร (Symmetry) แบบจุดรอบศูนย์กลาง
        center = self.size - 1  # สำหรับ 9x9 ค่าพิกัดสูงสุดคือ 8
        symmetry_count = 0
        matched = set()
        
        for i, (r, c) in enumerate(coords):
            if i in matched: continue
            
            target_r, target_c = center - r, center - c
            
            for j in range(i + 1, total_rules):
                if j not in matched and coords[j] == (target_r, target_c):
                    symmetry_count += 1
                    matched.add(i)
                    matched.add(j)
                    break
                    
        max_pairs = total_rules / 2.0
        S_x = symmetry_count / max_pairs if max_pairs > 0 else 0.0

        # 3. B(x): คะแนนการกระจายตัว (Balance)
        sub = int(math.sqrt(self.size))
        counts = [0] * self.size  # เก็บจำนวนกติกาในตารางย่อย 3x3 ทั้ง 9 ช่อง
        
        for r, c in coords:
            box_idx = (r // sub) * sub + (c // sub)
            counts[box_idx] += 1
            
        box_range = max(counts) - min(counts)
        B_x = 1.0 - (box_range / total_rules)

        # 4. F(x): คำนวณค่าความเหมาะสมรวม (Total Fitness)
        w1 = 0.2  
        w2 = 0.3  
        w3 = 0.5  
        
        F_x = (w1 * S_x) + (w2 * B_x) + (w3 * P_x)

        return (max(0.0, min(1.0, F_x)),)

    def decode(self, ind):
        # ล็อกสถานะ random ชั่วคราวเพื่อให้เส้นเลื้อยแบบสุ่มแต่คงที่สำหรับโครโมโซมเดิม
        current_state = random.getstate()
        random.seed(hash(tuple(ind)))
        
        coords = []
        for i in range(0, len(ind), 2):
            coords.append((ind[i], ind[i+1]))
        
        cages, thermos, modulos = [], [], {}
        colors = ["#FFCCCC", "#CCFFCC", "#CCE5FF", "#FFF0C1", "#E5CCFF", "#F0F0F0", "#FFDDC1", "#C1FFD7"]
        
        idx_cage_end = self.n_cages
        idx_thermo_end = self.n_cages + self.n_thermos
        
        # ตัวแปรสำหรับจดจำพิกัดที่ถูกกติกาจองพื้นที่ไปแล้ว
        occupied = set()
        
        for i in range(0, idx_cage_end):
            r, c = coords[i]
            template_idx = (r * c + r + c) % len(self.cage_templates) 
            template = self.cage_templates[template_idx]
            current_cage = []
            valid_shape = True
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                # เช็กว่าอยู่ในกระดานและยังไม่โดนจอง
                if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in occupied:
                    current_cage.append((nr, nc))
                else:
                    valid_shape = False; break
            
            if valid_shape:
                s = sum(self.grid[x][y] for x, y in current_cage)
                cages.append((s, current_cage, colors[i % len(colors)]))
                occupied.update(current_cage)
            else:
                if (r, c) not in occupied:
                    cages.append((self.grid[r][c], [(r,c)], "#999999"))
                    occupied.add((r, c))

        for i in range(idx_cage_end, idx_thermo_end):
            r, c = coords[i]
            if (r, c) in occupied:
                continue
            path = self.run_dfs_thermo(r, c, occupied)
            if len(path) > 1: 
                thermos.append(path)
                occupied.update(path)
        
        for i in range(idx_thermo_end, len(coords)):
            r, c = coords[i]
            if (r, c) not in occupied:
                modulos[(r,c)] = (2, self.grid[r][c] % 2)
                occupied.add((r, c))

        random.setstate(current_state)
        return cages, thermos, modulos

    def run_dfs_thermo(self, r, c, occupied, max_len=6):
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
            
            random.shuffle(neighbors)
            
            for nr, nc in neighbors:
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if (nr, nc) not in path and (nr, nc) not in occupied:
                        if self.grid[nr][nc] > self.grid[cr][cc]:
                            stack.append((nr, nc, path + [(nr, nc)]))
        return best_path

class ConstraintDesignerGA(ConstraintDesignerBase):
    def __init__(self, base_grid, counts, size=9, status_callback=None, stop_event=None):
        super().__init__(base_grid, counts, size, status_callback, stop_event)
        if not hasattr(creator, "DesignFitnessMax"):
            creator.create("DesignFitnessMax", base.Fitness, weights=(1.0,))
            creator.create("DesignIndividual", list, fitness=creator.DesignFitnessMax)
        
        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_coord", random.randint, 0, self.size - 1)
        self.toolbox.register("individual", tools.initRepeat, creator.DesignIndividual, self.toolbox.attr_coord, n=self.gene_len)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self.eval_layout)
        self.toolbox.register("mate", tools.cxTwoPoint)
        self.toolbox.register("mutate", tools.mutUniformInt, low=0, up=self.size-1, indpb=GameConfig.DESIGN_MUTATION_RATE)
        self.toolbox.register("select", tools.selTournament, tournsize=3)

    def search(self):
        start_pop_size = int(GameConfig.DESIGN_POP_SIZE * GameConfig.DESIGN_INITIAL_BOOST)
        pop = self.toolbox.population(n=start_pop_size)
        fits = list(map(self.toolbox.evaluate, pop))
        for ind, fit in zip(pop, fits): ind.fitness.values = fit
        if GameConfig.DESIGN_INITIAL_BOOST > 1.0: pop = tools.selBest(pop, GameConfig.DESIGN_POP_SIZE)
        best_fit = -99999; stag = 0; start_time = time.time()
        
        if self.status_callback: self.status_callback(f"GA: Pop {len(pop)}, Stagnant {GameConfig.DESIGN_MAX_STAGNANT}")

        for g in range(GameConfig.DESIGN_GENS):
            if self.stop_event and self.stop_event.is_set(): break
            if time.time() - start_time > GameConfig.DESIGN_MAX_DURATION: 
                if self.status_callback: self.status_callback("GA: Time limit reached."); break

            offspring = list(map(self.toolbox.clone, self.toolbox.select(pop, len(pop))))
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < GameConfig.DESIGN_CROSSOVER_RATE: 
                    self.toolbox.mate(child1, child2); del child1.fitness.values, child2.fitness.values
            for mutant in offspring:
                if random.random() < GameConfig.DESIGN_MUTATION_RATE:
                    self.toolbox.mutate(mutant); del mutant.fitness.values
            
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fits = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fits): ind.fitness.values = fit
            
            pop.sort(key=lambda x: x.fitness.values[0], reverse=True)
            elite_count = int(GameConfig.DESIGN_POP_SIZE * GameConfig.DESIGN_MAINTAIN)
            if elite_count > 0: pop[:] = pop[:elite_count] + offspring[:(GameConfig.DESIGN_POP_SIZE - elite_count)]
            else: pop[:] = offspring

            curr_best = max(ind.fitness.values[0] for ind in pop)
            best_ind = pop[0] 
            
            if curr_best > best_fit: best_fit = curr_best; stag = 0
            else: stag += 1
            
            if self.status_callback:
                self.status_callback((g, curr_best, list(best_ind))) 
            
            if stag >= GameConfig.DESIGN_MAX_STAGNANT: break
        return tools.selBest(pop, 1)[0]

    def run(self):
        best_ind = self.search()
        return self.decode(best_ind)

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
    for path in thermos:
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
        for path in self.thermos:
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
        
        # --- เปลี่ยนเป็น Dictionary คลังตาราง ---
        self.grid_pool = {}      # สำหรับตารางที่รอใช้ GA
        self.designed_pool = {}  # สำหรับตารางที่ผ่านการจัดด้วย GA แล้ว
        
        self.cages, self.thermos, self.modulos = [], [], {}
        self.fixed_grid = None; self.full_solution = None; self.milp_gen_instance = None 
        self.plot_lines = {}; self.results_store = {}
        self.history_data = [] 
        self.is_running = False; self.current_run_params = "" 
        self.last_phase5_item_id = None 
        self.current_designer = None 
        self.temp_best_genome = None
        self.temp_structures = None

        # UI Control Vars
        self.var_phase1_delay = tk.DoubleVar(value=0.01) 
        self.pause_event = threading.Event()
        self.pause_event.set()
        
        self.current_step = 0 
        self.step_descriptions = {
            0: "1. Start: Ready to initialize variables",
            1: "2. Phase I: Construct Full Matrix (MILP - Eq 1-4)",
            2: "3. Phase II: Create Puzzle/Holes (Visualized)",
            3: "4. Phase III: Check Initial Uniqueness (Visualized)",
            4: "5. Phase IV: Layout Optimization (Coordinates)",
            5: "6. Phase V: Instantiate Constraints (Shapes/Paths)",
            6: "7. Phase VI: Calculate Logic (Values/Colors)"
        }
        self.batch_total = 0; self.batch_current = 0
        self.msg_queue = queue.Queue(); self.stop_event = threading.Event()
        self.preview_mask = None 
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
        
        self.ent_stagnant = add_row(frm_evo, "Max. Stagnant", "50")
        self.ent_design_gens = add_row(frm_evo, "Max. Gens", "100") 
        self.ent_design_pop = add_row(frm_evo, "Population", "50")
        self.ent_design_cx = add_row(frm_evo, "Crossover Prob", "0.8")
        self.ent_design_mut = add_row(frm_evo, "Mutation Prob", "0.2")
        self.ent_boost = add_row(frm_evo, "Initial Boost", "2.0", "x")
        tk.Frame(frm_evo, height=1, bg="#ccc").pack(fill=tk.X, pady=3)
        self.ent_maintain = add_row(frm_evo, "Maintain", "5", "%")
        r_inbreed = tk.Frame(frm_evo, bg="#f0f0f0"); r_inbreed.pack(fill=tk.X, pady=1)
        tk.Label(r_inbreed, text="Inbreeding", width=12, anchor="e", bg="#f0f0f0").pack(side=tk.LEFT)
        self.combo_inbreeding = ttk.Combobox(r_inbreed, width=15)
        self.combo_inbreeding['values'] = ("Incestuous (90)", "Ideal (75)", "Borderline (50)", "Questionable (0)")
        self.combo_inbreeding.set("Ideal (75)")
        self.combo_inbreeding.pack(side=tk.LEFT, padx=5)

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
        
        frm_table = tk.Frame(self.tab_record); frm_table.pack(fill=tk.BOTH, expand=True)
        cols = ("Algo", "Pen", "Gens", "Time", "Init", "Final", "Params")
        self.tree = ttk.Treeview(frm_table, columns=cols, show='headings', height=4) 
        scrollbar = ttk.Scrollbar(frm_table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.heading("Algo", text="Algo"); self.tree.column("Algo", width=80)
        self.tree.heading("Pen", text="Pen"); self.tree.column("Pen", width=40)
        self.tree.heading("Gens", text="Gen"); self.tree.column("Gens", width=40)
        self.tree.heading("Time", text="Time"); self.tree.column("Time", width=50)
        self.tree.heading("Init", text="Init"); self.tree.column("Init", width=40) 
        self.tree.heading("Final", text="Final"); self.tree.column("Final", width=40) 
        self.tree.heading("Params", text="Parameters"); self.tree.column("Params", width=150)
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

        # --- เพิ่มปุ่มคลังเก็บข้อมูล 2 ส่วน ---
        frm_pools = tk.Frame(left, bg="#f0f0f0"); frm_pools.pack(fill=tk.X, pady=(5, 5))
        tk.Button(frm_pools, text="🗂️ เปิดคลังตารางรอจัด (Grid Pool)", command=self.open_grid_pool_gallery, bg="#00BCD4", fg="black", font=("Arial", 9, "bold")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        tk.Button(frm_pools, text="🏆 เปิดคลังผลลัพธ์ (Designed)", command=self.open_designed_pool_gallery, bg="#FFC107", fg="black", font=("Arial", 9, "bold")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        tk.Button(frm_manage, text="🧪 Auto Experiment (Tuning)", command=self.open_experiment_setup_window, bg="#673AB7", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        tk.Button(frm_manage, text="🛡️ Robustness Test", command=self.run_robustness_test, bg="#FF5722", fg="white").pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        self.lbl_status = tk.Label(left, text="Waiting...", bg="#f0f0f0", fg="gray", font=("Arial", 10)); self.lbl_status.pack(pady=2)
        self.lbl_accuracy = tk.Label(left, text="", bg="#f0f0f0", fg="black", font=("Arial", 10, "bold")); self.lbl_accuracy.pack(pady=1)

        right = tk.Frame(self.root, bg="white", padx=10, pady=10); right.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)
        self.canvas = tk.Canvas(right, bg="white"); self.canvas.pack(anchor="center", expand=True)
        self.toggle_runtime()

    def pop_up_solution_from_grid(self, grid, title="Solution"):
        """หน้าต่าง Popup เฉพาะกิจ สำหรับแสดงตารางที่ส่งเข้ามา"""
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
        """เปิดหน้าต่างแสดงตารางทั้งหมดที่อยู่ใน Grid Pool พร้อมกัน"""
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
            tk.Button(frm_btns, text="⚙️ รัน GA", command=lambda g_id=grid_id: self.run_ga_from_gallery(g_id, win), bg="#4CAF50", fg="white").pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0))
            
            col += 1
            if col > 3:
                col = 0
                row += 1

    def run_ga_from_gallery(self, grid_id, window):
        """เมื่อกดปุ่มรัน GA จากตารางใน Gallery"""
        window.destroy()
        selected_grid = self.grid_pool[grid_id]
        self.fixed_grid = selected_grid['fixed'].copy()
        self.full_solution = selected_grid['full'].copy()
        self.draw_grid(self.fixed_grid)
        self.lbl_status.config(text=f"Selected Grid {grid_id} for GA. Applying parameters...", fg="blue")
        
        self.current_step = 4
        self.update_step_ui()
        self.execute_phase_4()

    def open_designed_pool_gallery(self):
        """เปิดหน้าต่างแสดงตารางที่ผ่านการจัดกติกา (Designed) เสร็จแล้ว"""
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
                messagebox.showerror("Error", "กรุณากรอกตัวเลขคั่นด้วยลูกน้ำ (,) ให้ถูกต้อง เช่น 50, 100, 500\nและจำนวนรอบต้องเป็นจำนวนเต็มตั้งแต่ 1 ขึ้นไป")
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
            self.root.after(0, lambda: self.txt_genome_log.insert(tk.END, f"=== เริ่มการทดสอบ Grid ID: {grid_hash_id} ===\n"))
            
            for task_idx, task in enumerate(tasks):
                for rep in range(1, repeats + 1):
                    if self.stop_event.is_set():
                        break
                    
                    msg = f"Task {task_idx+1}/{len(tasks)} | Pop:{task['pop']} Gen:{task['gen']} CX:{task['cx']} Mut:{task['mut']} (Rep:{rep})"
                    self.root.after(0, lambda m=msg: self.lbl_status.config(text=m, fg="blue"))
                    
                    GameConfig.DESIGN_POP_SIZE = task['pop']
                    GameConfig.DESIGN_GENS = task['gen']
                    GameConfig.DESIGN_CROSSOVER_RATE = task['cx']
                    GameConfig.DESIGN_MUTATION_RATE = task['mut']
                    GameConfig.DESIGN_MAX_STAGNANT = task['gen']
                    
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
                        f"Chrom: {current_genome}\n"
                        f"-" * 70 + "\n"
                    )
                    
                    self.root.after(0, lambda m=log_entry: self.txt_genome_log.insert(tk.END, m))
                    self.root.after(0, lambda: self.txt_genome_log.see(tk.END))
                    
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
                
                self.root.after(0, lambda: messagebox.showinfo("Done", f"บันทึกผลการทดสอบแล้วลงไฟล์:\n{file_name}\n\nโครโมโซมทั้งหมดแสดงอยู่ในหน้าจอ Log แล้ว"))
            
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
                
                self.root.after(0, lambda m=f"Robustness Test Run {i}/{total_runs} - Phase 1 (MILP)": self.lbl_status.config(text=m, fg="magenta"))
                
                p1 = SudokuMILPGeneratorPhase1(GameConfig.SIZE)
                if not p1.generate(): continue
                full_sol = p1.grid.copy()
                
                self.root.after(0, lambda m=f"Robustness Test Run {i}/{total_runs} - Phase 2 (Punch Holes)": self.lbl_status.config(text=m, fg="magenta"))
                
                p2 = SudokuMILPGeneratorPhase2Only(full_sol, GameConfig.SIZE, self.diff_var.get())
                p2.phase2_create_puzzle()
                fixed_grid = p2.puzzle_grid.copy()
                
                self.root.after(0, lambda m=f"Robustness Test Run {i}/{total_runs} - Phase 4 (GA Designer)": self.lbl_status.config(text=m, fg="magenta"))
                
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
                
                self.root.after(0, lambda r=robust_results[-1]: self.txt_genome_log.insert(tk.END, f"Run {r['Run_ID']}: Fit={r['Fitness_Score']:.2f}, Time={r['Time_Sec']}s\n"))
                self.root.after(0, lambda: self.txt_genome_log.see(tk.END))
                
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
        
        with self.msg_queue.mutex:
            self.msg_queue.queue.clear()
        
        self.stop_event.clear() 
        # self.grid_pool = {} 
        # self.designed_pool = {}
        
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
        while self.current_step < 6: self.go_next_step(); self.root.update()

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
        self.lbl_status.config(text="Phase I: Generating Full Grid (MILP - Instant)...", fg="blue")
        self.btn_next.config(state="disabled"); self.btn_back.config(state="disabled")
        
        self.stop_event.clear()
        self.pause_event.set()
        self.is_running = True
        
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
            
            gen = SudokuMILPGeneratorPhase1(GameConfig.SIZE, update_cb, status_cb)
            success = gen.generate()
            
            if success:
                self.full_solution = gen.grid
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
        self.stop_event.clear(); self.pause_event.set()
        self.is_running = True
        self.btn_stop.config(state="normal"); self.btn_pause.config(state="normal", text="⏸ Pause")
        threading.Thread(target=self.run_phase2_thread, daemon=True).start()
        self.root.after(100, self.check_queue)

    def run_phase2_thread(self):
        try:
            milp = SudokuMILPGeneratorPhase2Only(self.full_solution, GameConfig.SIZE, self.diff_var.get())
            success = milp.phase2_create_puzzle()
            if not success: self.msg_queue.put(("PHASE2_FINISH", False, None)); return
            self.msg_queue.put(("PHASE2_PREVIEW", milp.puzzle_mask))
            delay = float(self.var_phase1_delay.get()); time.sleep(max(1.0, delay * 50)) 
            target_mask = milp.puzzle_mask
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
        self.lbl_status.config(text="Phase III: Checking Uniqueness (Visualized)...", fg="orange")
        self.btn_next.config(state="disabled"); self.btn_back.config(state="disabled")
        self.stop_event.clear(); self.pause_event.set()
        self.is_running = True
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
        def restart_phase2(): win.destroy(); self.current_step = 1; self.go_next_step()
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
    def execute_phase_4(self):
        try:
            GameConfig.DESIGN_GENS = int(self.ent_design_gens.get()) 
            GameConfig.DESIGN_POP_SIZE = int(self.ent_design_pop.get())
            GameConfig.DESIGN_CROSSOVER_RATE = float(self.ent_design_cx.get())
            GameConfig.DESIGN_MUTATION_RATE = float(self.ent_design_mut.get())
            
            GameConfig.DESIGN_MAX_STAGNANT = int(self.ent_stagnant.get())
            GameConfig.DESIGN_INITIAL_BOOST = float(self.ent_boost.get())
            inbreed_str = self.combo_inbreeding.get()
            inbreed_val = int(inbreed_str.split('(')[1].split(')')[0])
            GameConfig.DESIGN_INBREEDING = float(inbreed_val) / 100.0
            GameConfig.DESIGN_MAINTAIN = float(self.ent_maintain.get()) / 100.0
            GameConfig.DESIGN_ALGO = "GA" 
            if self.var_runtime_enable.get():
                h = int(self.ent_dur_h.get()); m = int(self.ent_dur_m.get()); GameConfig.DESIGN_MAX_DURATION = (h * 3600) + (m * 60)
            else: GameConfig.DESIGN_MAX_DURATION = float('inf')
            counts = (int(self.spin_cages.get()), int(self.spin_thermos.get()), int(self.spin_modulos.get()))
        except Exception as e:
            messagebox.showerror("Error", f"Invalid Input in Evolutionary Options: {e}"); return
        
        if self.full_solution is None: messagebox.showerror("Error", "No grid available. Run Phase 1-3 first."); return
        self.lbl_status.config(text=f"Phase IV: Optimizing Layout Geometry ({GameConfig.DESIGN_ALGO})...", fg="blue")
        self.btn_next.config(state="disabled")
        
        self.stop_event.clear()
        self.is_running = True
        self.btn_stop.config(state="normal")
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
            
            self.current_designer = ConstraintDesignerGA(self.full_solution, counts=counts, size=GameConfig.SIZE, status_callback=handle_design_callback, stop_event=self.stop_event)
            
            best_ind_genome = self.current_designer.search()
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
        if self.temp_best_genome is None:
            messagebox.showerror("Error", "No layout generated from Phase 4."); return

        if self.full_solution is None:
            messagebox.showerror("Error", "No full solution grid available.")
            return

        if self.current_designer is not None:
            self.current_designer.grid = self.full_solution

        self.lbl_status.config(text="Phase V: Determining shapes and paths (DFS/Templates)...", fg="purple")
        
        cages, thermos, modulos = self.current_designer.decode(self.temp_best_genome)
        
        self.temp_structures = (cages, thermos, modulos)
        
        self.draw_phase5_preview_shapes(cages, thermos, modulos)
        
        self.lbl_status.config(text=f"Phase V Complete: Shapes Instantiated. Ready for Logic...", fg="purple")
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
        self.tree.insert("", "end", values=(f"Design ({GameConfig.DESIGN_ALGO})", int(final_score), total_gens, f"{dur:.2f}s", initial_clues, initial_clues, "Design Mode"), tags=("Success",))
        
        item_id = self.tree.get_children()[-1]
        self.results_store[item_id] = {
            'grid': self.fixed_grid, 
            'constraints': (self.cages, self.thermos, self.modulos),
            'history': list(self.design_data_history), 
            'label': f"Design ({GameConfig.DESIGN_ALGO})"
        }
        self.last_phase5_item_id = item_id 
        self.current_step = 7 # Done

        # =========================================================
        # แก้ไข: เพิ่มเวลา (time.time()) เข้าไปผสมตอนสร้าง ID
        # =========================================================
        grid_str = str(self.fixed_grid.tolist())
        unique_seed = grid_str + str(time.time()) # เอาเวลาปัจจุบันมาต่อท้าย String
        
        # รหัสจะได้ออกมาไม่ซ้ำกันแน่นอน 100%
        design_id = "DSGN-" + hashlib.md5(unique_seed.encode()).hexdigest()[:6].upper()
        
        self.designed_pool[design_id] = {
            'grid': self.fixed_grid.copy(),
            'full': self.full_solution.copy(),
            'constraints': (self.cages, self.thermos, self.modulos),
            'score': final_score,
            'gens': total_gens
        }
        messagebox.showinfo("Saved to Designed Pool", f"จัดกติกาสำเร็จ!\nตารางถูกบันทึกไว้ใน Designed Pool รหัส: {design_id}")

    def _reset_plot_ui(self):
        self.ax.clear(); self.ax.set_title("Design Optimization Progress"); self.ax.set_xlabel("Gen/Iter"); self.ax.set_ylabel("Fitness Score")
        self.ax.grid(True, linestyle='--', alpha=0.7); self.plot_lines = {}; self.canvas_plot.draw()

    def log_chromosome_info(self, gen, score, genome):
        if gen == 0:
            self.txt_genome_log.delete(1.0, tk.END)
            n_cages = int(self.spin_cages.get())
            n_thermos = int(self.spin_thermos.get())
            n_modulos = int(self.spin_modulos.get())
            
            idx_cage_end = n_cages * 2
            idx_thermo_end = idx_cage_end + (n_thermos * 2)
            idx_modulo_end = idx_thermo_end + (n_modulos * 2)
            
            p_pop = GameConfig.DESIGN_POP_SIZE
            p_gen = GameConfig.DESIGN_GENS
            p_cx  = GameConfig.DESIGN_CROSSOVER_RATE
            p_mut = GameConfig.DESIGN_MUTATION_RATE
            
            info_text = (
                f"=== GA PARAMETERS ===\n"
                f"Population Size: {p_pop}\n"
                f"Max Gens: {p_gen}\n"
                f"Crossover Prob: {p_cx}\n"
                f"Mutation Prob: {p_mut}\n"
                f"----------------------------------------------------------------------\n"
                f"Chromosome Length: {len(genome)}\n"
                f"  • Cages [0:{idx_cage_end}] -> {n_cages} items\n"
                f"  • Thermos [{idx_cage_end}:{idx_thermo_end}] -> {n_thermos} items\n"
                f"  • Modulos [{idx_thermo_end}:{idx_modulo_end}] -> {n_modulos} items\n"
                f"{'-'*70}\n"
            )
            self.txt_genome_log.insert(tk.END, info_text)

        log_text = f"Gen: {gen:03d} | Fit: {score:>7.2f} | Chrom: {genome}\n"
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
            client = pymongo.MongoClient("mongodb://10.96.51.98:27017/")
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
            for path in getattr(self, 'thermos', []):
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

            if algo_type == "GA": self.current_run_params = f"Pop:{GameConfig.GA_POP_SIZE}, Mut:{GameConfig.GA_MUTATION_PROB}, Cross:{GameConfig.GA_CROSSOVER_PROB}, Elite:{GameConfig.GA_ELITE_COUNT}"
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

    # --- DRAWING FUNCTIONS ---
    def draw_grid(self, grid_to_show):
        self.canvas.delete("all")
        size = GameConfig.SIZE; sub_size = GameConfig.SUB_SIZE
        screen_size = 650; cell_s = screen_size // size; margin = 10
        width = cell_s * size + 2 * margin; self.canvas.config(width=width, height=width)
        
        if self.preview_mask is not None:
            for r in range(size):
                for c in range(size):
                    if self.preview_mask[r][c] == 0: 
                        x, y = margin + c * cell_s, margin + r * cell_s
                        self.canvas.create_rectangle(x, y, x+cell_s, y+cell_s, fill="#FFCDD2", outline="white")

        for t, path, col in self.cages:
            for r,c in path: x,y = margin+c*cell_s, margin+r*cell_s; self.canvas.create_rectangle(x,y,x+cell_s,y+cell_s, fill=col, outline="white")
            r0, c0 = path[0]; self.canvas.create_text(margin+c0*cell_s+2, margin+r0*cell_s+2, text=str(t), anchor="nw", font=("Arial", max(6, int(cell_s/4)), "bold"))
        
        for i in range(size + 1):
            p = margin + i * cell_s; w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin+size*cell_s, width=w); self.canvas.create_line(margin, p, margin+size*cell_s, p, width=w)
        
        for path in self.thermos:
            pts = []; 
            for r,c in path: pts.extend([margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2])
            self.canvas.create_line(pts, fill="#555", width=max(2, cell_s//6), capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path: r0, c0 = path[0]; bx, by = margin+c0*cell_s+cell_s/2, margin+r0*cell_s+cell_s/2; br = cell_s//3.5; self.canvas.create_oval(bx-br, by-br, bx+br, by+br, fill="#555", outline="#555")
        
        for (r, c), (div, rem) in self.modulos.items():
            x, y = margin + c * cell_s, margin + r * cell_s
            self.canvas.create_oval(x+cell_s-20, y+2, x+cell_s-2, y+20, fill="#E0E0E0", outline="#999")
            txt = "O" if rem == 1 else "E" 
            self.canvas.create_text(x+cell_s-11, y+11, text=txt, font=("Arial", 8, "bold"), fill="#555")

        for r in range(size):
            for c in range(size):
                val = grid_to_show[r][c]
                if val != 0:
                    is_clue = (self.fixed_grid is not None and self.fixed_grid[r][c] != 0)
                    weight = "bold" if is_clue else "normal"
                    if is_clue:
                        color = "black"
                    else:
                        if self.full_solution is not None and self.full_solution[r][c] != 0:
                             color = "#0044CC" if val == self.full_solution[r][c] else "red"
                        else: color = "#0044CC"
                    self.canvas.create_text(margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2, text=str(val), font=("Arial", max(8, int(cell_s/2)), weight), fill=color)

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
        for i in range(0, len(genome), 2):
            coords.append((genome[i], genome[i+1]))

        n_cages = int(self.spin_cages.get())
        n_thermos = int(self.spin_thermos.get())
        
        idx_cage_end = n_cages
        idx_thermo_end = n_cages + n_thermos

        for i in range(0, idx_cage_end):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-3, y-3, x+3, y+3, fill="red", outline="red")

        for i in range(idx_cage_end, idx_thermo_end):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-3, y-3, x+3, y+3, fill="blue", outline="blue")

        for i in range(idx_thermo_end, len(coords)):
            r, c = coords[i]
            x, y = margin + c * cell_s + cell_s/2, margin + r * cell_s + cell_s/2
            self.canvas.create_oval(x-3, y-3, x+3, y+3, fill="green", outline="green")

        for r in range(size):
            for c in range(size):
                if self.fixed_grid[r][c] != 0:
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

        for _, path, _ in cages_raw:
            for r, c in path:
                x, y = margin+c*cell_s, margin+r*cell_s
                self.canvas.create_rectangle(x+2, y+2, x+cell_s-2, y+cell_s-2, outline="#555", dash=(4,2), width=2)
        
        for path in thermos_raw:
            pts = []
            for r, c in path: pts.extend([margin+c*cell_s+cell_s/2, margin+r*cell_s+cell_s/2])
            self.canvas.create_line(pts, fill="#555", width=max(2, cell_s//6), capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path:
                r0, c0 = path[0]; bx, by = margin+c0*cell_s+cell_s/2, margin+r0*cell_s+cell_s/2
                br = cell_s//3.5
                self.canvas.create_oval(bx-br, by-br, bx+br, by+br, outline="#555", width=2)

        for (r, c) in modulos_raw.keys():
            x, y = margin + c * cell_s, margin + r * cell_s
            self.canvas.create_oval(x+cell_s-20, y+2, x+cell_s-2, y+20, outline="#555", width=2)
        
        for r in range(size):
            for c in range(size):
                if self.fixed_grid[r][c] != 0:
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
                    if self.current_step == 1: self.draw_grid(msg[1])
                elif msg_type == "PHASE2_UPDATE":
                    if self.current_step == 2: self.draw_grid(msg[1])
                elif msg_type == "PHASE3_UPDATE":
                    if self.current_step == 3: self.draw_grid(msg[1])
                elif msg_type == "PHASE4_PREVIEW_UPDATE":
                    if self.current_step == 4:
                        gen = msg[1]
                        score = msg[2]
                        genome = msg[3]
                        self.log_chromosome_info(gen, score, genome)
                        self.draw_phase4_preview_dots(genome)
                
                elif msg_type == "PHASE_STATUS":
                    status_text = msg[1]
                    if status_text.startswith("LOG_EQ5:"):
                        clean_text = status_text.replace("LOG_EQ5:", "")
                        self.lbl_status.config(text=clean_text, fg="blue")
                        self.txt_genome_log.insert(tk.END, f"{clean_text}\n")
                        self.txt_genome_log.see(tk.END)
                    else:
                        self.lbl_status.config(text=status_text, fg="magenta") 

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
                        
                        # --- สร้างรหัส ID จากข้อมูลตาราง ---
                        grid_str = str(self.fixed_grid.tolist())
                        grid_id = "GRID-" + hashlib.md5(grid_str.encode()).hexdigest()[:6].upper()
                        
                        # บันทึกลง Dictionary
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
        self.tree.insert("", "end", values=(f"{label} #{self.batch_current}", int(penalty), gens, f"{dur:.2f}s", "-", "-", self.current_run_params), tags=(status,))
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