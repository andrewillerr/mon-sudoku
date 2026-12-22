import random
import math
import time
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
    DESIGN_INITIAL_BOOST = 2.0      
    DESIGN_MAINTAIN = 0.05          
    DESIGN_MAX_DURATION = 999999    
    
    # --- MOO WEIGHTS ---
    WEIGHT_BALANCE = 0.4
    WEIGHT_SPACE = 0.6    

# ==============================================================================
# 2. DESIGNER BASE (Multi-Objective: Weighted Sum Method)
# ==============================================================================
class ConstraintDesignerBase:
    def __init__(self, base_grid, counts, size=9):
        self.grid = base_grid
        self.size = size
        self.n_cages, self.n_thermos, self.n_modulos = counts
        self.total_items = self.n_cages + self.n_thermos + self.n_modulos
        
        # --- CHANGED ---
        # โครโมโซมเก็บแค่ตำแหน่ง (r, c) ต่อกติกา 1 รายการ -> 2 ยีนต่อรายการ
        # (เดิมเก็บ 3 ยีน คือ r, c, param — param ถูกตัดออกแล้วให้ decode()
        #  เป็นผู้เลือกรูปทรง/ความยาวเองแบบ greedy แทน)
        self.gene_len = self.total_items * 2

        self.cage_templates = [
            [(0,0)],                 # 1-Cell
            [(0,0), (0,1)],         # 2-Horizontal
            [(0,0), (1,0)],         # 2-Vertical
            [(0,0), (0,1), (0,2)],  # 3-Horizontal
            [(0,0), (1,0), (2,0)],  # 3-Vertical
            [(0,0), (1,0), (2,0), (2,1), (2,2)],  # L-Shape 
            [(0,0), (0,1), (0,2), (1,1), (2,1)],  # T-Shape 
            [(0,0), (0,1), (1,0), (1,1)], # Square
            [(0,0), (0,1), (1,1), (1,2)] # Z-Shape
        ]

    # --- NEW ---
    def pick_cage_template(self, r, c, occupied):
        """
        เลือกแม่แบบรูปทรงกรงแบบ greedy: สุ่มลำดับการลองแม่แบบทั้ง 8 แบบ
        แล้วคืนแม่แบบแรกที่วางแล้ว (1) อยู่ในขอบเขตตารางครบทุกช่อง และ
        (2) ไม่ทับกับ occupied เลยแม้แต่ช่องเดียว
        ถ้าไม่มีแม่แบบใดวางได้แบบไม่ชนเลย จะ fallback กลับไปใช้แม่แบบแรก
        ที่สุ่มได้ (พฤติกรรมเดิม ยอมให้ชนได้)
        """
        order = list(range(len(self.cage_templates)))
        random.shuffle(order)
        fallback_template = self.cage_templates[order[0]]

        for t_idx in order:
            template = self.cage_templates[t_idx]
            cells = [(r + dr, c + dc) for dr, dc in template]
            in_bounds = all(0 <= nr < self.size and 0 <= nc < self.size for nr, nc in cells)
            if not in_bounds:
                continue
            no_overlap = all((nr, nc) not in occupied for nr, nc in cells)
            if no_overlap:
                return template

        return fallback_template

    def decode(self, ind, for_eval=False):
        current_state = random.getstate()
        random.seed(hash(tuple(ind)))
        
        cages, thermos, modulos = [], [], {}
        colors = ["#FFCCCC", "#CCFFCC", "#CCE5FF", "#FFF0C1", "#E5CCFF", "#F0F0F0", "#FFDDC1", "#C1FFD7"]
        
        occupied = set() 
        total_req_cells = 0 
        
        idx = 0
        
        # --- CHANGED: อ่านแค่ r, c (2 ยีน) แล้วให้ pick_cage_template เลือกรูปทรง ---
        for i in range(self.n_cages):
            r, c = ind[idx], ind[idx + 1]
            idx += 2

            template = self.pick_cage_template(r, c, occupied)

            current_cage = []
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    current_cage.append((nr, nc))
                    occupied.add((nr, nc)) 
            total_req_cells += len(template)
            
            if current_cage:
                s = sum(self.grid[x][y] for x, y in current_cage)
                cages.append((s, current_cage, colors[i % len(colors)]))

        # --- CHANGED: อ่านแค่ r, c (2 ยีน) แล้วให้ DFS ยืดความยาวเองตาม occupied ---
        for i in range(self.n_thermos):
            r, c = ind[idx], ind[idx + 1]
            idx += 2
            path = self.run_dfs_thermo_overlap(r, c, occupied)
            if len(path) > 1: 
                thermos.append(path)
                for pr, pc in path: occupied.add((pr, pc))
            total_req_cells += len(path)   # นับความยาว "ที่วางได้จริง" ไม่ใช่ max_len ที่ขอ
        
        # --- CHANGED: อ่านแค่ r, c (2 ยีน) ---
        for i in range(self.n_modulos):
            r, c = ind[idx], ind[idx + 1]
            idx += 2 
            modulos[(r,c)] = (2, self.grid[r][c] % 2)
            occupied.add((r, c))
            total_req_cells += 1

        random.setstate(current_state)
        
        if for_eval: return cages, thermos, modulos, len(occupied), total_req_cells
        return cages, thermos, modulos

    # --- CHANGED: รับ occupied เข้ามาด้วย เพื่อไม่ให้เส้นเทอร์โมมิเตอร์เดินทับกติกาอื่น ---
    def run_dfs_thermo_overlap(self, r, c, occupied, max_len=9):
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
                    if ((nr, nc) not in path
                            and (nr, nc) not in occupied
                            and self.grid[nr][nc] > self.grid[cr][cc]):
                        stack.append((nr, nc, path + [(nr, nc)]))
        return best_path

    def eval_layout(self, ind):
        cages, thermos, modulos, unique_cells, total_req_cells = self.decode(ind, for_eval=True)
        
        sub = int(math.sqrt(self.size))
        counts = [0] * self.size  
        total_rules = len(cages) + len(thermos) + len(modulos)
        
        if total_rules == 0 or total_req_cells == 0: 
            ind.f_balance = 0.0
            ind.f_space = 0.0
            return (0.0,) 

        for _, path, _ in cages:
            if path: counts[(path[0][0] // sub) * sub + (path[0][1] // sub)] += 1
        for path in thermos:
            if path: counts[(path[0][0] // sub) * sub + (path[0][1] // sub)] += 1
        for (r, c) in modulos.keys():
            counts[(r // sub) * sub + (c // sub)] += 1
            
        box_range = max(counts) - min(counts)
        f_balance = 1.0 - (box_range / max(1, total_rules))
        f_space = unique_cells / total_req_cells
        
        ind.f_balance = f_balance
        ind.f_space = f_space
        
        w1 = GameConfig.WEIGHT_BALANCE
        w2 = GameConfig.WEIGHT_SPACE
        fitness = (w1 * f_balance) + (w2 * f_space)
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
        # gene_len ตอนนี้คือ total_items * 2 (คำนวณอัตโนมัติใน __init__ ของ Base แล้ว)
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
            
        fitness_history, balance_history, space_history = [], [], []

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
            
            fitness_history.append(curr_best.fitness.values[0])
            balance_history.append(getattr(curr_best, 'f_balance', 0.0))
            space_history.append(getattr(curr_best, 'f_space', 0.0))
            
            if curr_best.fitness.values[0] >= 1.0: 
                break
            
        # คืนค่าประชากรรุ่นสุดท้าย (pop) เพื่อนำไปใช้วาดกราฟสมการด้วย
        return tools.selBest(pop, 1)[0], fitness_history, balance_history, space_history, pop


# ==============================================================================
# 4. GUI APP สำหรับแสดงผล (Tkinter + Matplotlib)
# ==============================================================================
class SudokuDesignerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku GA Designer - WSM & Objectives Tracking")
        
        # ขยายความกว้างหน้าต่าง เพื่อให้รองรับกราฟแบบ 2 รูป (Subplots)
        self.root.geometry("1280x750") 
        
        self.dummy_grid = [
            [5, 3, 4, 6, 7, 8, 9, 1, 2], [6, 7, 2, 1, 9, 5, 3, 4, 8], [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3], [4, 2, 6, 8, 5, 3, 7, 9, 1], [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4], [2, 8, 7, 4, 1, 9, 6, 3, 5], [3, 4, 5, 2, 8, 6, 1, 7, 9]
        ]
        self.cages, self.thermos, self.modulos = [], [], {}
        
        frm_left = tk.Frame(self.root, width=650, bg="white")
        frm_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        frm_right = tk.Frame(self.root, width=630, padx=15, pady=10)
        frm_right.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.canvas = tk.Canvas(frm_left, bg="white")
        self.canvas.pack(anchor="center", expand=True)
        self.draw_grid()

        tk.Label(frm_right, text="ตั้งค่ากติกา", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))
        
        frm_diff = tk.Frame(frm_right)
        frm_diff.pack(fill=tk.X, pady=2)
        
        self.diff_var = tk.StringVar(value="ปานกลาง")
        tk.Radiobutton(frm_diff, text="ง่ายมาก (6)", variable=self.diff_var, value="ง่ายมาก").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ง่าย (9)", variable=self.diff_var, value="ง่าย").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ปานกลาง (12)", variable=self.diff_var, value="ปานกลาง").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ยาก (15)", variable=self.diff_var, value="ยาก").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ยากมาก (18)", variable=self.diff_var, value="ยากมาก").pack(side=tk.LEFT)
        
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
        
        self.ent_w1 = create_param_input(frm_col2, "w1 (ความสมดุล):", GameConfig.WEIGHT_BALANCE)
        self.ent_w2 = create_param_input(frm_col2, "w2 (ไม่ทับซ้อน):", GameConfig.WEIGHT_SPACE)
        
        self.btn_run = tk.Button(frm_right, text="🚀 สุ่มวางกติกา (Run GA)", command=self.run_ga, 
                                 bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), pady=8)
        self.btn_run.pack(fill=tk.X, pady=10)
        
        self.lbl_status = tk.Label(frm_right, text="พร้อมใช้งาน", font=("Arial", 10), fg="#555")
        self.lbl_status.pack(pady=2)
        
        self.lbl_obj = tk.Label(frm_right, text="-", font=("Arial", 10, "bold"), fg="#2196F3")
        self.lbl_obj.pack(pady=2)
        
        # พื้นที่กราฟ
        frm_graph = tk.Frame(frm_right)
        frm_graph.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # สร้างกราฟ 2 ตัวแนวนอน (figsize จะกว้างขึ้น)
        self.fig = plt.figure(figsize=(6.5, 3.2), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=frm_graph)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def run_ga(self):
        try:
            GameConfig.DESIGN_POP_SIZE = int(self.ent_pop.get())
            GameConfig.DESIGN_GENS = int(self.ent_gen.get())
            GameConfig.DESIGN_CROSSOVER_RATE = float(self.ent_cx.get())
            GameConfig.DESIGN_MUTATION_RATE = float(self.ent_mut.get())
            w1_raw, w2_raw = float(self.ent_w1.get()), float(self.ent_w2.get())
            
            total_w = w1_raw + w2_raw
            if total_w == 0: raise ValueError("ผลรวมของ Weight ต้องไม่เป็น 0")
            
            GameConfig.WEIGHT_BALANCE = w1_raw / total_w
            GameConfig.WEIGHT_SPACE = w2_raw / total_w
            
            self.ent_w1.delete(0, tk.END); self.ent_w1.insert(0, f"{GameConfig.WEIGHT_BALANCE:.2f}")
            self.ent_w2.delete(0, tk.END); self.ent_w2.insert(0, f"{GameConfig.WEIGHT_SPACE:.2f}")

            if GameConfig.DESIGN_POP_SIZE < 3: return messagebox.showerror("Error", "Initial Pop ต้อง >= 3")
        except ValueError as ve: return messagebox.showerror("Error", f"กรุณากรอกตัวเลขให้ถูกต้อง\n{str(ve)}")
            
        diff = self.diff_var.get()
        if diff == "ง่ายมาก": counts = (6, 6, 6)
        elif diff == "ง่าย": counts = (9, 9, 9)
        elif diff == "ปานกลาง": counts = (12, 12, 12)
        elif diff == "ยาก": counts = (15, 15, 15)
        elif diff == "ยากมาก": counts = (18, 18, 18)
        else: counts = (12, 12, 12)
            
        self.lbl_status.config(text=f"กำลังรัน GA (โหมด: {diff})...", fg="blue")
        self.lbl_obj.config(text="รอผลลัพธ์...")
        self.root.update()
        
        start_time = time.time()
        
        designer = ConstraintDesignerGA(base_grid=self.dummy_grid, counts=counts)
        # รับ final_pop มาใช้วาดจุดประชากรบนแกน Objective ด้วย
        best_genome, fit_hist, bal_hist, spc_hist, final_pop = designer.search()
        self.cages, self.thermos, self.modulos = designer.decode(best_genome)
        
        dur = time.time() - start_time
        score = best_genome.fitness.values[0]
        f_bal = getattr(best_genome, 'f_balance', 0.0)
        f_spc = getattr(best_genome, 'f_space', 0.0)
        
        dist_to_ideal = math.sqrt((1 - f_bal) ** 2 + (1 - f_spc) ** 2)
        
        self.lbl_status.config(text=f"รันสำเร็จ! ใช้เวลา {dur:.2f} วินาที", fg="green" if score > 0.5 else "orange")
        self.lbl_obj.config(text=f"🏆 Fitness: {score:.4f}  |  ⚖️ Balance: {f_bal:.4f}  |  🧩 Space: {f_spc:.4f}  |  📏 ระยะห่างจาก Ideal(1,1): {dist_to_ideal:.4f}")
        
        self.draw_grid()
        self.update_plot(fit_hist, bal_hist, spc_hist, best_genome, final_pop)

    def update_plot(self, fit_hist, bal_hist, spc_hist, best_genome, final_pop):
        self.fig.clf() # เคลียร์พื้นที่กราฟเก่า
        
        # -------------------------------------------------------------
        # 1. กราฟด้านซ้าย (History Tracking)
        # -------------------------------------------------------------
        ax1 = self.fig.add_subplot(121)
        ax1.set_title("Fitness over Generations", fontsize=9, fontweight='bold')
        ax1.set_xlabel("Generation", fontsize=8)
        ax1.set_ylabel("Score", fontsize=8)
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.set_ylim([-0.05, 1.05])
        ax1.tick_params(axis='both', labelsize=8)
        
        ax1.plot(range(len(fit_hist)), fit_hist, color="#FF5722", label="Fitness", linewidth=2)
        ax1.plot(range(len(bal_hist)), bal_hist, color="#4CAF50", label="f1(Balance)", linestyle="--", alpha=0.8)
        ax1.plot(range(len(spc_hist)), spc_hist, color="#2196F3", label="f2(Space)", linestyle="-.", alpha=0.8)
        
        # มาร์คจุด Optimal ที่ดีที่สุด
        best_gen = fit_hist.index(max(fit_hist))
        ax1.plot(best_gen, fit_hist[best_gen], 'ro', markersize=4, label="Optimal")
        
        ax1.legend(loc="lower right", fontsize=7)

        # -------------------------------------------------------------
        # 2. กราฟด้านขวา (Objective Space -> Contour Plot ของ Fitness)
        # -------------------------------------------------------------
        w1 = GameConfig.WEIGHT_BALANCE
        w2 = GameConfig.WEIGHT_SPACE
        
        ax2 = self.fig.add_subplot(122)
        ax2.set_title(f"Fitness Contour: {w1:.2f}(f1) + {w2:.2f}(f2)", fontsize=9, fontweight='bold')
        ax2.set_xlabel("Balance (f1)", fontsize=8)
        ax2.set_ylabel("Space (f2)", fontsize=8)
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1])
        ax2.tick_params(axis='both', labelsize=8)

        # 2.1 สร้างกริดค่า fitness = w1*f1 + w2*f2 ทั่วพื้นที่ objective space [0,1]x[0,1]
        f1_grid = np.linspace(0, 1, 150)
        f2_grid = np.linspace(0, 1, 150)
        F1, F2 = np.meshgrid(f1_grid, f2_grid)
        Z = w1 * F1 + w2 * F2

        # พื้นหลังไล่สี: เขียว = fitness สูง (ใกล้ optimal), แดง = fitness ต่ำ
        cf = ax2.contourf(F1, F2, Z, levels=20, cmap="RdYlGn", vmin=0, vmax=1, alpha=0.85)
        cs = ax2.contour(F1, F2, Z, levels=10, colors="white", linewidths=0.6, alpha=0.7)
        ax2.clabel(cs, inline=True, fontsize=6, fmt="%.2f")

        cbar = self.fig.colorbar(cf, ax=ax2, shrink=0.85, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        cbar.set_label("Fitness", fontsize=7)

        # 2.2 จุด Ideal (มุมขวาบน (1,1) คือจุดที่ดีที่สุดที่เป็นไปได้ตามทฤษฎี, fitness = w1+w2 = 1)
        ax2.scatter([1], [1], marker="*", s=220, color="gold", edgecolors="black",
                    linewidths=1, zorder=6, label="Ideal Point (1,1)")

        # 2.3 วาดการกระจายตัวของประชากรในรุ่นสุดท้าย (Final Pop Scatter)
        f1_vals = [getattr(ind, 'f_balance', 0.0) for ind in final_pop]
        f2_vals = [getattr(ind, 'f_space', 0.0) for ind in final_pop]
        ax2.scatter(f1_vals, f2_vals, color="white", edgecolors="#333333",
                    linewidths=0.4, alpha=0.85, s=14, zorder=4, label="Population")

        # 2.4 จุดที่ดีที่สุดที่ GA หาได้ (Best Found) + เส้นระยะห่างไปยังจุด Ideal
        best_f1 = getattr(best_genome, 'f_balance', 0.0)
        best_f2 = getattr(best_genome, 'f_space', 0.0)

        ax2.plot([best_f1, 1], [best_f2, 1], color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax2.scatter([best_f1], [best_f2], color="blue", s=60, edgecolors="black",
                    linewidths=1, zorder=5, label="Best Found")

        dist_to_ideal = math.sqrt((1 - best_f1) ** 2 + (1 - best_f2) ** 2)
        mid_x, mid_y = (best_f1 + 1) / 2, (best_f2 + 1) / 2
        ax2.annotate(f"d={dist_to_ideal:.3f}", xy=(mid_x, mid_y), fontsize=7, fontweight='bold',
                     color="black", ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.85))

        ax2.legend(loc="lower left", fontsize=6, framealpha=0.9)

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
        
        for t, path, col in self.cages:
            for r, c in path: 
                x, y = margin + c * cell_s, margin + r * cell_s
                self.canvas.create_rectangle(x, y, x + cell_s, y + cell_s, fill=col, outline="white")
            if path:
                r0, c0 = path[0]
                self.canvas.create_text(margin + c0 * cell_s + 3, margin + r0 * cell_s + 3, text=str(t), anchor="nw", font=("Arial", 10, "bold"))
        
        for i in range(size + 1):
            p = margin + i * cell_s
            w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin + size * cell_s, width=w)
            self.canvas.create_line(margin, p, margin + size * cell_s, p, width=w)
        
        thermo_colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4", "#8D6E63", "#FFEB3B"]
        for i, path in enumerate(self.thermos):
            t_color = thermo_colors[i % len(thermo_colors)]
            pts = []
            for r, c in path: pts.extend([margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2])
            if len(pts) >= 4: self.canvas.create_line(pts, fill=t_color, width=12, capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path:
                r0, c0 = path[0]
                bx, by = margin + c0 * cell_s + cell_s / 2, margin + r0 * cell_s + cell_s / 2
                self.canvas.create_oval(bx - 15, by - 15, bx + 15, by + 15, fill=t_color, outline=t_color)
        
        for (r, c), (div, rem) in self.modulos.items():
            x, y = margin + c * cell_s, margin + r * cell_s
            self.canvas.create_oval(x + cell_s - 22, y + 4, x + cell_s - 4, y + 22, fill="#E0E0E0", outline="#999")
            txt = "O" if rem == 1 else "E" 
            self.canvas.create_text(x + cell_s - 13, y + 13, text=txt, font=("Arial", 9, "bold"), fill="#333")

        for r in range(size):
            for c in range(size):
                val = self.dummy_grid[r][c]
                if val != 0:
                    self.canvas.create_text(margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2, text=str(val), font=("Arial", 16, "bold"), fill="#212121")

if __name__ == "__main__":
    root = tk.Tk()
    app = SudokuDesignerGUI(root)
    root.mainloop()