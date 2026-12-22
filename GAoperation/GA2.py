import random
import math
import time
from collections import Counter
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from deap import base, creator, tools

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==============================================================================
# 1. CONFIGURATION GLOBAL (อัปเดตค่าได้จาก GUI)
# ==============================================================================
class GameConfig:
    SIZE = 9
    SUB_SIZE = 3
    
    # --- DESIGNER PARAMS ---
    DESIGN_POP_SIZE = 50            
    DESIGN_GENS = 100               
    DESIGN_CROSSOVER_RATE = 0.8     
    DESIGN_MUTATION_RATE = 0.2      
    
    DESIGN_MAX_STAGNANT = 50        
    DESIGN_STAGNANT_THRESHOLD = 0.00000000000000000001   # <--- เกณฑ์ %change ที่ถือว่า "ไม่ขยับ" (หน่วย %)
    DESIGN_INITIAL_BOOST = 2.0      
    DESIGN_MAINTAIN = 0.05          # <--- ตัวแปร Elitism Rate
    DESIGN_MAX_DURATION = 999999    
    
    # --- MOO WEIGHTS (F(x) = w1*S(x) + w2*B(x) + w3*P(x)) ---
    WEIGHT_SYMMETRY = 0.2   # w1: คะแนนความสมมาตร S(x)
    WEIGHT_BALANCE = 0.3    # w2: คะแนนการกระจายตัว B(x)
    WEIGHT_SPACE = 0.5      # w3: คะแนนการไม่ซ้อนทับ P(x)

# ==============================================================================
# 2. DESIGNER BASE (Decoupled Architecture - อนุญาตให้ทับซ้อนกันได้ 100%)
# ==============================================================================
class ConstraintDesignerBase:
    def __init__(self, base_grid, counts, size=9):
        self.grid = base_grid
        self.size = size
        self.n_cages, self.n_thermos, self.n_modulos = counts
        self.total_items = self.n_cages + self.n_thermos + self.n_modulos
        self.gene_len = self.total_items * 2

        self.cage_templates = [
            [(0,0)],                 
            [(0,0), (0,1)],         
            [(0,0), (1,0)],         
            [(0,0), (0,1), (0,2)],  
            [(0,0), (1,0), (2,0)],  
            [(0,0), (1,0), (2,0), (2,1), (2,2)],  
            [(0,0), (0,1), (0,2), (1,1), (2,1)],  
            [(0,0), (0,1), (1,0), (1,1)], 
            [(0,0), (0,1), (1,1), (1,2)] 
        ]

    def pick_cage_template(self, r, c):
        order = list(range(len(self.cage_templates)))
        random.shuffle(order)
        for t_idx in order:
            template = self.cage_templates[t_idx]
            cells = [(r + dr, c + dc) for dr, dc in template]
            in_bounds = all(0 <= nr < self.size and 0 <= nc < self.size for nr, nc in cells)
            if in_bounds: return template
        return self.cage_templates[0]

    def run_dfs_thermo_overlap(self, r, c, max_len=9):
        """
        หาเส้นทางตัวเลข 'เพิ่มขึ้นเรื่อยๆ' (strictly increasing) ที่ยาวที่สุดจริง
        เริ่มจาก (r, c) ด้วย memoized DFS (แก้ปัญหาเดิมที่จำกัด 50 iterations
        และ pop แบบ LIFO แบบสุ่ม ทำให้บางทีเจอทางตันเร็วแล้วไม่ backtrack
        กลับไปหาทางที่ยาวกว่า จึงได้เส้นที่สั้นกว่าที่ควรจะเป็น)

        หมายเหตุ: เนื่องจากตัวเลขในตารางมีค่า 1-9 เท่านั้น เส้นทางที่เริ่มจาก
        ค่าสูง (เช่น 6, 7, 8) จะมีความยาวสูงสุดที่เป็นไปได้จำกัดตามธรรมชาติ
        (เริ่ม 6 ได้สูงสุด 4 ช่อง: 6-7-8-9, เริ่ม 4 ได้สูงสุด 6 ช่อง: 4-5-6-7-8-9)
        ฟังก์ชันนี้รับประกันว่าจะหาเส้นทางที่ยาวที่สุดเท่าที่เป็นไปได้จากจุดเริ่มนั้นเสมอ
        """
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1),
                      (-1, -1), (-1, 1), (1, -1), (1, 1)]
        memo = {}

        def longest_from(cr, cc):
            if (cr, cc) in memo:
                return memo[(cr, cc)]

            dirs = directions[:]
            random.shuffle(dirs)  # สุ่มลำดับ เพื่อให้ได้เส้นทางที่หลากหลายเวลามีทางยาวเท่ากันหลายทาง

            best_next = []
            for dr, dc in dirs:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if self.grid[nr][nc] > self.grid[cr][cc]:
                        sub_path = longest_from(nr, nc)
                        if len(sub_path) > len(best_next):
                            best_next = sub_path

            result = [(cr, cc)] + best_next
            if len(result) > max_len:
                result = result[:max_len]
            memo[(cr, cc)] = result
            return result

        return longest_from(r, c)

    def decode(self, ind, for_eval=False):
        current_state = random.getstate()
        random.seed(hash(tuple(ind)))
        
        cages, thermos, modulos = [], [], []
        # ปรับสี Cage ให้เข้มขึ้นสำหรับการวาดเป็นเส้นขอบ (Outline)
        cage_palette = ["#D32F2F", "#1976D2", "#388E3C", "#FBC02D", "#8E24AA", "#F57C00", "#0288D1", "#7CB342", "#C2185B", "#512DA8", "#0097A6", "#E64A19"]
        thermo_palette = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4", "#8D6E63", "#FFEB3B", "#F44336", "#3F51B5", "#009688", "#795548"]
        
        occupied = set() 
        total_req_cells = 0 
        idx = 0
        
        placed_cages = [] 
        for i in range(self.n_cages):
            r, c = ind[idx], ind[idx + 1]
            idx += 2
            
            template = self.pick_cage_template(r, c)
            current_cage = []
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    current_cage.append((nr, nc))
                    occupied.add((nr, nc)) 
            total_req_cells += len(template)
            
            if current_cage:
                s = sum(self.grid[x][y] for x, y in current_cage)
                expanded_area = set((cr+dr, cc+dc) for cr, cc in current_cage for dr in [-1,0,1] for dc in [-1,0,1])
                used_colors = set(p_col for p_path, p_col in placed_cages if any(pc in expanded_area for pc in p_path))
                avail_colors = [col for col in cage_palette if col not in used_colors]
                chosen_col = avail_colors[0] if avail_colors else random.choice(cage_palette)
                
                placed_cages.append((current_cage, chosen_col))
                cages.append((s, current_cage, chosen_col))

        placed_thermos = []
        for i in range(self.n_thermos):
            r, c = ind[idx], ind[idx + 1]
            idx += 2
            
            path = self.run_dfs_thermo_overlap(r, c)
            for pr, pc in path: occupied.add((pr, pc))
            expanded_area = set((cr+dr, cc+dc) for cr, cc in path for dr in [-1,0,1] for dc in [-1,0,1])
            used_colors = set(p_col for p_path, p_col in placed_thermos if any(pc in expanded_area for pc in p_path))
            avail_colors = [col for col in thermo_palette if col not in used_colors]
            chosen_col = avail_colors[0] if avail_colors else random.choice(thermo_palette)
            
            placed_thermos.append((path, chosen_col))
            thermos.append((path, chosen_col))
            total_req_cells += len(path) 
        
        for i in range(self.n_modulos):
            r, c = ind[idx], ind[idx + 1]
            idx += 2 
            modulos.append(((r, c), (2, self.grid[r][c] % 2)))
            occupied.add((r, c))
            total_req_cells += 1

        random.setstate(current_state)
        if for_eval: return cages, thermos, modulos, len(occupied), total_req_cells
        return cages, thermos, modulos

    def eval_layout(self, ind):
        sub = int(math.sqrt(self.size))
        counts = [0] * self.size  
        unique_points = set()
        points = []
        total_rules = len(ind) // 2
        
        for idx in range(0, len(ind), 2):
            r, c = ind[idx], ind[idx+1]
            counts[(r // sub) * sub + (c // sub)] += 1
            unique_points.add((r, c)) 
            points.append((r, c))
            
        box_range = max(counts) - min(counts)
        f_balance = 1.0 - (box_range / max(1, total_rules))
        f_overlap = len(unique_points) / max(1, total_rules)
        
        point_counts = Counter(points)
        processed = set()
        symmetric_pairs = 0
        for (r, c), cnt in point_counts.items():
            if (r, c) in processed: continue
            mirror = (self.size - 1 - r, self.size - 1 - c)
            processed.add((r, c))
            if mirror == (r, c): continue  
            mirror_cnt = point_counts.get(mirror, 0)
            symmetric_pairs += min(cnt, mirror_cnt)
            processed.add(mirror)
            
        max_pairs = total_rules // 2  
        f_symmetry = min(1.0, symmetric_pairs / max(1, max_pairs))
        
        ind.f_symmetry = f_symmetry
        ind.f_balance = f_balance
        ind.f_space = f_overlap
        
        w1 = GameConfig.WEIGHT_SYMMETRY
        w2 = GameConfig.WEIGHT_BALANCE
        w3 = GameConfig.WEIGHT_SPACE
        fitness = (w1 * f_symmetry) + (w2 * f_balance) + (w3 * f_overlap)
        return (fitness,)
    
# ==============================================================================
# 3. GA DESIGNER 
# ==============================================================================
class ConstraintDesignerGA(ConstraintDesignerBase):
    def __init__(self, base_grid, counts, size=9):
        super().__init__(base_grid, counts, size)
        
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
        pop = self.toolbox.population(n=int(GameConfig.DESIGN_POP_SIZE * GameConfig.DESIGN_INITIAL_BOOST))
        fits = list(map(self.toolbox.evaluate, pop))
        for ind, fit in zip(pop, fits): ind.fitness.values = fit
        
        if GameConfig.DESIGN_INITIAL_BOOST > 1.0: 
            pop = tools.selBest(pop, GameConfig.DESIGN_POP_SIZE)
            
        fitness_history, symmetry_history, balance_history, space_history = [], [], [], []

        prev_best_fit = None      # เก็บค่า fitness ที่ดีที่สุดของ gen ก่อนหน้า
        stagnant_count = 0        # นับจำนวน gen สะสมทั้งหมดที่ %change ต่ำกว่า threshold (ไม่ต้องติดกัน)
        stop_reason_code = "MAX_GEN"   # เก็บสาเหตุที่หยุด เพื่อเอาไปโชว์ที่ GUI

        for g in range(GameConfig.DESIGN_GENS):
            offspring = list(map(self.toolbox.clone, self.toolbox.select(pop, len(pop))))
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < GameConfig.DESIGN_CROSSOVER_RATE: 
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values, child2.fitness.values
                    
            for mutant in offspring:
                if random.random() < GameConfig.DESIGN_MUTATION_RATE:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values
            
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fits = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fits): ind.fitness.values = fit
            
            pop.sort(key=lambda x: x.fitness.values[0], reverse=True)
            
            elite_count = int(GameConfig.DESIGN_POP_SIZE * GameConfig.DESIGN_MAINTAIN)
            if elite_count > 0: 
                pop[:] = pop[:elite_count] + offspring[:(GameConfig.DESIGN_POP_SIZE - elite_count)]
            else: 
                pop[:] = offspring

            curr_best = pop[0]
            curr_best_fit = curr_best.fitness.values[0]
            
            fitness_history.append(curr_best_fit)
            symmetry_history.append(getattr(curr_best, 'f_symmetry', 0.0))
            balance_history.append(getattr(curr_best, 'f_balance', 0.0))
            space_history.append(getattr(curr_best, 'f_space', 0.0))
            
            # --- เงื่อนไขหยุดที่ 1: เจอคำตอบสมบูรณ์แบบ ---
            if curr_best_fit >= 1.0: 
                stop_reason_code = "OPTIMAL"
                break

            # --- เงื่อนไขหยุดที่ 2: % การเปลี่ยนแปลงของ fitness นิ่ง (นับสะสม ไม่ต้องติดต่อกัน) ---
            # สูตร: %change = (abs(ค่าใหม่ - ค่าเก่า) / ค่าใหม่) * 100
            if prev_best_fit is not None:
                denom = curr_best_fit if curr_best_fit != 0 else 1e-9  # กันหารด้วยศูนย์
                pct_change = (abs(curr_best_fit - prev_best_fit) / abs(denom)) * 100

                if pct_change < GameConfig.DESIGN_STAGNANT_THRESHOLD:
                    stagnant_count += 1   # นับสะสมตลอดทั้งรัน แม้ gen ก่อนหน้าจะขยับเกิน threshold ก็ไม่รีเซ็ต

                if stagnant_count >= GameConfig.DESIGN_MAX_STAGNANT:
                    stop_reason_code = "STAGNANT"
                    break
            
            prev_best_fit = curr_best_fit
            
        return (tools.selBest(pop, 1)[0], fitness_history, symmetry_history,
                balance_history, space_history, pop, stop_reason_code)

# ==============================================================================
# 4. GUI APP สำหรับแสดงผล (Tkinter + Matplotlib)
# ==============================================================================
class SudokuDesignerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku GA Designer - Decoupled Architecture")
        self.root.geometry("1100x700") 
        
        self.dummy_grid = [
            [5, 3, 4, 6, 7, 8, 9, 1, 2], [6, 7, 2, 1, 9, 5, 3, 4, 8], [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3], [4, 2, 6, 8, 5, 3, 7, 9, 1], [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4], [2, 8, 7, 4, 1, 9, 6, 3, 5], [3, 4, 5, 2, 8, 6, 1, 7, 9]
        ]
        self.cages, self.thermos, self.modulos = [], [], []
        
        frm_left = tk.Frame(self.root, width=650, bg="white")
        frm_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        frm_right = tk.Frame(self.root, width=450, padx=15, pady=10)
        frm_right.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.canvas = tk.Canvas(frm_left, bg="white")
        self.canvas.pack(anchor="center", expand=True)
        self.draw_grid()

        tk.Label(frm_right, text="ตั้งค่ากติกา", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))
        
        frm_diff = tk.Frame(frm_right)
        frm_diff.pack(fill=tk.X, pady=2)
        
        self.diff_var = tk.StringVar(value="ปานกลาง")
        tk.Radiobutton(frm_diff, text="ง่ายมาก (8)", variable=self.diff_var, value="ง่ายมาก").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ง่าย (10)", variable=self.diff_var, value="ง่าย").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ปานกลาง (12)", variable=self.diff_var, value="ปานกลาง").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ยาก (14)", variable=self.diff_var, value="ยาก").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ยากมาก (16)", variable=self.diff_var, value="ยากมาก").pack(side=tk.LEFT)
        
        ttk.Separator(frm_right, orient='horizontal').pack(fill='x', pady=10)
        
        frm_params = tk.Frame(frm_right)
        frm_params.pack(fill=tk.X)
        
        frm_col1 = tk.Frame(frm_params)
        frm_col1.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        frm_col2 = tk.Frame(frm_params)
        frm_col2.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(frm_col1, text="พารามิเตอร์ GA", font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 5))
        tk.Label(frm_col2, text="น้ำหนัก (Weights)", font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 5))
        
        def create_param_input(parent, label, default_val):
            frm = tk.Frame(parent)
            frm.pack(fill=tk.X, pady=2)
            tk.Label(frm, text=label, width=15, anchor="e").pack(side=tk.LEFT, padx=5)
            ent = tk.Entry(frm, width=7, justify="center")
            ent.insert(0, str(default_val))
            ent.pack(side=tk.LEFT)
            return ent

        self.ent_pop = create_param_input(frm_col1, "Initial Pop:", GameConfig.DESIGN_POP_SIZE)
        self.ent_gen = create_param_input(frm_col1, "Max Gen:", GameConfig.DESIGN_GENS)
        self.ent_cx = create_param_input(frm_col1, "Crossover (0-1):", GameConfig.DESIGN_CROSSOVER_RATE)
        self.ent_mut = create_param_input(frm_col1, "Mutation (0-1):", GameConfig.DESIGN_MUTATION_RATE)
        self.ent_elite = create_param_input(frm_col1, "Elitism (0-1):", GameConfig.DESIGN_MAINTAIN)
        self.ent_stagnant_gen = create_param_input(frm_col1, "Max Stagnant:", GameConfig.DESIGN_MAX_STAGNANT)
        self.ent_stag_thresh = create_param_input(frm_col1, "Stagnant %:", GameConfig.DESIGN_STAGNANT_THRESHOLD)
        
        self.ent_w1 = create_param_input(frm_col2, "w1 (สมมาตร):", GameConfig.WEIGHT_SYMMETRY)
        self.ent_w2 = create_param_input(frm_col2, "w2 (กระจาย):", GameConfig.WEIGHT_BALANCE)
        self.ent_w3 = create_param_input(frm_col2, "w3 (ไม่ทับ):", GameConfig.WEIGHT_SPACE)
        
        self.btn_run = tk.Button(frm_right, text="🚀 สุ่มวางกติกา (Run GA)", command=self.run_ga, 
                                 bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), pady=8)
        self.btn_run.pack(fill=tk.X, pady=10)
        
        self.lbl_status = tk.Label(frm_right, text="พร้อมใช้งาน", font=("Arial", 10), fg="#555")
        self.lbl_status.pack(pady=2)
        
        self.lbl_obj = tk.Label(frm_right, text="-", font=("Arial", 10, "bold"), fg="#2196F3")
        self.lbl_obj.pack(pady=2)
        
        frm_graph = tk.Frame(frm_right)
        frm_graph.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.fig = plt.figure(figsize=(4.5, 3), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=frm_graph)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def run_ga(self):
        try:
            GameConfig.DESIGN_POP_SIZE = int(self.ent_pop.get())
            GameConfig.DESIGN_GENS = int(self.ent_gen.get())
            GameConfig.DESIGN_CROSSOVER_RATE = float(self.ent_cx.get())
            GameConfig.DESIGN_MUTATION_RATE = float(self.ent_mut.get())
            GameConfig.DESIGN_MAINTAIN = float(self.ent_elite.get())
            GameConfig.DESIGN_MAX_STAGNANT = int(self.ent_stagnant_gen.get())
            GameConfig.DESIGN_STAGNANT_THRESHOLD = float(self.ent_stag_thresh.get())
            
            w1_raw, w2_raw, w3_raw = float(self.ent_w1.get()), float(self.ent_w2.get()), float(self.ent_w3.get())
            total_w = w1_raw + w2_raw + w3_raw
            if total_w == 0: raise ValueError("ผลรวมของ Weight ต้องไม่เป็น 0")
            
            GameConfig.WEIGHT_SYMMETRY = w1_raw / total_w
            GameConfig.WEIGHT_BALANCE = w2_raw / total_w
            GameConfig.WEIGHT_SPACE = w3_raw / total_w
            
            self.ent_w1.delete(0, tk.END); self.ent_w1.insert(0, f"{GameConfig.WEIGHT_SYMMETRY:.2f}")
            self.ent_w2.delete(0, tk.END); self.ent_w2.insert(0, f"{GameConfig.WEIGHT_BALANCE:.2f}")
            self.ent_w3.delete(0, tk.END); self.ent_w3.insert(0, f"{GameConfig.WEIGHT_SPACE:.2f}")

            if GameConfig.DESIGN_POP_SIZE < 3: return messagebox.showerror("Error", "Initial Pop ต้อง >= 3")
        except ValueError as ve: return messagebox.showerror("Error", f"กรุณากรอกตัวเลขให้ถูกต้อง\n{str(ve)}")
            
        diff = self.diff_var.get()
        if diff == "ง่ายมาก": counts = (8, 8, 8)
        elif diff == "ง่าย": counts = (10, 10, 10)
        elif diff == "ปานกลาง": counts = (12, 12, 12)
        elif diff == "ยาก": counts = (14, 14, 14)
        elif diff == "ยากมาก": counts = (18, 18, 18)
        else: counts = (12, 12, 12)
            
        self.lbl_status.config(text=f"กำลังรัน GA (โหมด: {diff})...", fg="blue")
        self.lbl_obj.config(text="รอผลลัพธ์...")
        self.root.update()
        
        start_time = time.time()
        
        designer = ConstraintDesignerGA(base_grid=self.dummy_grid, counts=counts)
        best_genome, fit_hist, sym_hist, bal_hist, spc_hist, final_pop, stop_reason_code = designer.search()
        
        self.cages, self.thermos, self.modulos, u_cells, t_cells = designer.decode(best_genome, for_eval=True)
        
        dur = time.time() - start_time
        f_sym = getattr(best_genome, 'f_symmetry', 0.0)
        f_bal = getattr(best_genome, 'f_balance', 0.0)
        f_ovl_area = u_cells / t_cells if t_cells > 0 else 0.0 
        final_score = (GameConfig.WEIGHT_SYMMETRY * f_sym) + (GameConfig.WEIGHT_BALANCE * f_bal) + (GameConfig.WEIGHT_SPACE * f_ovl_area)
        
        stopped_gen = len(fit_hist)

        reason_map = {
            "OPTIMAL": "พบคำตอบที่ดีที่สุด",
            "STAGNANT": f"Fitness นิ่ง (%change < {GameConfig.DESIGN_STAGNANT_THRESHOLD}% สะสมครบ {GameConfig.DESIGN_MAX_STAGNANT} gen)",
            "MAX_GEN": "ครบจำนวน Gen"
        }
        stop_reason = reason_map.get(stop_reason_code, "ไม่ทราบสาเหตุ")
            
        self.lbl_status.config(text=f"รันสำเร็จ! ใช้เวลา {dur:.2f} วินาที (หยุดที่ Gen {stopped_gen}/{GameConfig.DESIGN_GENS} - {stop_reason})", fg="green")
        self.lbl_obj.config(text=f"🏆 Score: {final_score:.20f} | 🔄 Sym: {f_sym:.20f} | ⚖️ Balance: {f_bal:.20f} | 🧩 Area: {f_ovl_area:.20f}")        
        self.draw_grid()
        self.update_plot(fit_hist, sym_hist, bal_hist, spc_hist)

    def update_plot(self, fit_hist, sym_hist, bal_hist, spc_hist):
        self.fig.clf() 
        ax = self.fig.add_subplot(111)
        ax.set_title("GA Evolution (Point Coordinates Only)", fontsize=10, fontweight='bold')
        ax.set_xlabel("Generation", fontsize=9)
        ax.set_ylabel("Score", fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_ylim([-0.05, 1.05])
        ax.tick_params(axis='both', labelsize=8)
        
        ax.plot(range(len(fit_hist)), fit_hist, color="#FF5722", label="Overall Fitness", linewidth=2.5)
        ax.plot(range(len(sym_hist)), sym_hist, color="#9C27B0", label="S(x) Symmetry", linestyle=":", alpha=0.8)
        ax.plot(range(len(bal_hist)), bal_hist, color="#4CAF50", label="B(x) Balance", linestyle="--", alpha=0.8)
        ax.plot(range(len(spc_hist)), spc_hist, color="#2196F3", label="P(x) No-overlap", linestyle="-.", alpha=0.8)
        
        best_gen = fit_hist.index(max(fit_hist))
        ax.plot(best_gen, fit_hist[best_gen], 'ro', markersize=5, label="Optimal Found")
        ax.legend(loc="lower right", fontsize=7)

        self.fig.tight_layout()
        self.canvas_plot.draw()

    def draw_grid(self):
        self.canvas.delete("all")
        size = GameConfig.SIZE
        sub_size = GameConfig.SUB_SIZE
        screen_size = 550 
        cell_s = screen_size // size
        margin = 20
        
        width = cell_s * size + 2 * margin
        self.canvas.config(width=width, height=width)
        
        # 1. วาดเส้นขอบกรง (Cage Outlines) ไม่ใช้การระบายสี
        cell_drawn_count = Counter()
        for t, path, col in self.cages:
            for r, c in path:
                # คำนวณ Inset หากมีกรงตกในช่องเดียวกันมากกว่า 1 กรง เส้นขอบจะบีบเล็กลงมาอยู่ด้านใน
                inset = 3 + (cell_drawn_count[(r, c)] * 5)
                cell_drawn_count[(r, c)] += 1
                
                x, y = margin + c * cell_s + inset, margin + r * cell_s + inset
                x2, y2 = margin + (c + 1) * cell_s - inset, margin + (r + 1) * cell_s - inset
                
                # เปลี่ยนจาก fill เป็นเส้นประ (dash) และใช้ outline ตามสีที่สุ่มได้
                self.canvas.create_rectangle(x, y, x2, y2, fill="", outline=col, width=3, dash=(5, 3))
        
        # 2. วาดเส้นและกระเปาะ Thermo
        for path, t_color in self.thermos:
            pts = []
            for r, c in path: pts.extend([margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2])
            
            if len(pts) >= 4: 
                self.canvas.create_line(pts, fill=t_color, width=12, capstyle=tk.ROUND, joinstyle=tk.ROUND)
                
            if path:
                r0, c0 = path[0]
                bx, by = margin + c0 * cell_s + cell_s / 2, margin + r0 * cell_s + cell_s / 2
                self.canvas.create_oval(bx - 14, by - 14, bx + 14, by + 14, fill=t_color, outline=t_color)
        
        # 3. ตีเส้นตารางกระดานหลัก
        for i in range(size + 1):
            p = margin + i * cell_s
            w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin + size * cell_s, width=w)
            self.canvas.create_line(margin, p, margin + size * cell_s, p, width=w)
            
        # 4. วาดข้อความผลรวมกรง 
        cage_counts = Counter()
        for t, path, col in self.cages:
            if path:
                r0, c0 = path[0]
                offset_y = cage_counts[(r0, c0)] * 14 
                cage_counts[(r0, c0)] += 1
                cx, cy = margin + c0 * cell_s + 4, margin + r0 * cell_s + 4 + offset_y
                
                self.canvas.create_rectangle(cx-1, cy-1, cx+15, cy+13, fill="white", outline="")
                # ใช้สีเดียวกับเส้นขอบกรงเป็นสีตัวหนังสือ เพื่อให้ดูง่ายว่าเลขนี้คู่กับขอบสีไหน
                self.canvas.create_text(cx+1, cy+1, text=str(t), anchor="nw", font=("Arial", 9, "bold"), fill=col)

        # 5. วาดวงกลม Modulo 
        mod_counts = Counter()
        for (r, c), (div, rem) in self.modulos: 
            offset_y = mod_counts[(r, c)] * 18
            mod_counts[(r, c)] += 1
            x, y = margin + c * cell_s, margin + r * cell_s
            ox1, oy1 = x + cell_s - 18, y + 4 + offset_y
            ox2, oy2 = x + cell_s - 4, y + 18 + offset_y
            self.canvas.create_oval(ox1, oy1, ox2, oy2, fill="#E0E0E0", outline="#666")
            txt = "O" if rem == 1 else "E" 
            self.canvas.create_text((ox1+ox2)/2, (oy1+oy2)/2, text=txt, font=("Arial", 8, "bold"), fill="#222")

        # 6. วาดตัวเลขศูนย์กลางกระดาน 
        for r in range(size):
            for c in range(size):
                val = self.dummy_grid[r][c]
                if val != 0:
                    tx, ty = margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2
                    self.canvas.create_text(tx, ty, text=str(val), font=("Arial", 16, "bold"), fill="white")
                    self.canvas.create_text(tx-1, ty-1, text=str(val), font=("Arial", 16, "bold"), fill="#111")

if __name__ == "__main__":
    root = tk.Tk()
    app = SudokuDesignerGUI(root)
    root.mainloop()