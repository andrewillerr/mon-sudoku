import random
import math
import time
from collections import Counter
import tkinter as tk
from tkinter import ttk, messagebox
from deap import base, creator, tools

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==============================================================================
# 1. CONFIGURATION GLOBAL  (ค่าเริ่มต้นตรงกับ MATLAB)
# ==============================================================================
class GameConfig:
    SIZE = 9
    SUB_SIZE = 3

    # --- DESIGNER PARAMS ---
    DESIGN_POP_SIZE = 500
    DESIGN_GENS = 1000
    DESIGN_CROSSOVER_RATE = 0.8
    DESIGN_MUTATION_RATE = 0.3     # ความน่าจะเป็นที่ "ทั้งตัว" จะถูก mutate (per individual)
    DESIGN_MAINTAIN = 0.05         # Elitism Rate
    TOURNAMENT_SIZE = 3

    # --- MOO WEIGHTS (F(x) = w1*S(x) + w2*B(x) + w3*P(x)) ---
    WEIGHT_SYMMETRY = 0.3
    WEIGHT_BALANCE = 0.2
    WEIGHT_SPACE = 0.5

# ==============================================================================
# 2. DESIGNER BASE
# ==============================================================================
class ConstraintDesignerBase:
    def __init__(self, counts, size=9):
        self.size = size
        self.n_cages, self.n_thermos, self.n_modulos = counts
        self.total_items = self.n_cages + self.n_thermos + self.n_modulos
        self.gene_len = self.total_items * 2

    def eval_layout(self, ind):
        sub = int(math.sqrt(self.size))
        counts = [0] * self.size
        points = []
        total_rules = len(ind) // 2

        for idx in range(0, len(ind), 2):
            r, c = ind[idx], ind[idx + 1]
            counts[(r // sub) * sub + (c // sub)] += 1
            points.append((r, c))

        box_range = max(counts) - min(counts)
        f_balance = 1.0 - (box_range / max(1, total_rules))
        f_overlap = len(set(points)) / max(1, total_rules)

        point_counts = Counter(points)
        processed = set()
        symmetric_pairs = 0
        for (r, c), cnt in point_counts.items():
            if (r, c) in processed:
                continue
            mirror = (self.size - 1 - r, self.size - 1 - c)
            processed.add((r, c))
            if mirror == (r, c):
                continue
            symmetric_pairs += min(cnt, point_counts.get(mirror, 0))
            processed.add(mirror)

        max_pairs = total_rules // 2
        f_symmetry = min(1.0, symmetric_pairs / max(1, max_pairs))

        ind.f_symmetry = f_symmetry
        ind.f_balance = f_balance
        ind.f_space = f_overlap

        fitness = (GameConfig.WEIGHT_SYMMETRY * f_symmetry
                   + GameConfig.WEIGHT_BALANCE * f_balance
                   + GameConfig.WEIGHT_SPACE * f_overlap)
        return (fitness,)

# ==============================================================================
# 3. GA DESIGNER (ลอจิกเดียวกับ MATLAB)
# ==============================================================================
class ConstraintDesignerGA(ConstraintDesignerBase):
    def __init__(self, counts, size=9):
        super().__init__(counts, size)

        if not hasattr(creator, "DesignFitnessMax"):
            creator.create("DesignFitnessMax", base.Fitness, weights=(1.0,))
            creator.create("DesignIndividual", list, fitness=creator.DesignFitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_coord", random.randint, 0, self.size - 1)
        self.toolbox.register("individual", tools.initRepeat, creator.DesignIndividual,
                              self.toolbox.attr_coord, n=self.gene_len)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self.eval_layout)

    # --- Tournament: สุ่ม k ตัวแบบไม่ซ้ำ (เหมือน randperm) แล้วเลือกตัวที่ fitness สูงสุด ---
    @staticmethod
    def tournament_selection(pop, k):
        contenders = random.sample(pop, k)
        return max(contenders, key=lambda x: x.fitness.values[0])

    # --- Two-point crossover: สลับช่วง [p1..p2] แบบ inclusive (เหมือน MATLAB) ---
    @staticmethod
    def crossover(c1, c2):
        p1, p2 = sorted(random.sample(range(len(c1)), 2))
        end = p2 + 1
        c1[p1:end], c2[p1:end] = c2[p1:end], c1[p1:end]
        return c1, c2

    # --- Uniform int mutation: แต่ละยีนมีโอกาส 1/gene_len ---
    def mutate(self, ind):
        prob = 1.0 / len(ind)
        for i in range(len(ind)):
            if random.random() < prob:
                ind[i] = random.randint(0, self.size - 1)
        return ind

    def search(self):
        POP = GameConfig.DESIGN_POP_SIZE

        # --- Initialization: ไม่มี initial boost ---
        pop = self.toolbox.population(n=POP)
        for ind in pop:
            ind.fitness.values = self.toolbox.evaluate(ind)

        fitness_history, symmetry_history, balance_history, space_history = [], [], [], []
        stop_reason_code = "MAX_GEN"

        for g in range(GameConfig.DESIGN_GENS):
            # --- Elitism: เก็บตัวดีที่สุดของรุ่นปัจจุบัน ---
            elite_count = int(POP * GameConfig.DESIGN_MAINTAIN)
            num_new = POP - elite_count
            elites = sorted(pop, key=lambda x: x.fitness.values[0], reverse=True)[:elite_count]

            # --- Selection: สร้าง offspring เฉพาะจำนวนที่ต้องเติม (num_new) ---
            offspring = [self.toolbox.clone(
                self.tournament_selection(pop, GameConfig.TOURNAMENT_SIZE)) for _ in range(num_new)]

            # --- Crossover (Two-Point) ---
            for i in range(0, num_new - 1, 2):
                if random.random() < GameConfig.DESIGN_CROSSOVER_RATE:
                    self.crossover(offspring[i], offspring[i + 1])
                    del offspring[i].fitness.values, offspring[i + 1].fitness.values

            # --- Mutation (ตัดสินใจทั้งตัวด้วย MUTATION_RATE แล้วค่อยกลายรายยีน 1/gene_len) ---
            for mutant in offspring:
                if random.random() < GameConfig.DESIGN_MUTATION_RATE:
                    self.mutate(mutant)
                    del mutant.fitness.values

            # --- Evaluate Offspring ---
            for ind in offspring:
                if not ind.fitness.valid:
                    ind.fitness.values = self.toolbox.evaluate(ind)

            # --- Replacement: elites + offspring (ไม่ sort/truncate ซ้ำ) ---
            pop = elites + offspring

            # --- สรุปผลประจำรุ่น: ใช้ pop[0] เหมือน fitness(1) ใน MATLAB ---
            best = pop[0]
            best_fit = best.fitness.values[0]
            fitness_history.append(best_fit)
            symmetry_history.append(best.f_symmetry)
            balance_history.append(best.f_balance)
            space_history.append(best.f_space)

            print(f"Gen {g + 1}: Best = {best_fit:.6f} | S(X)={best.f_symmetry:.4f}, "
                  f"B(X)={best.f_balance:.4f}, P(X)={best.f_space:.4f} | "
                  f"Chromosome: [ {' '.join(map(str, best))} ]")

            # --- เงื่อนไขหยุดเดียว: Optimal (MATLAB ไม่มี stagnant) ---
            if best_fit >= 1.0:
                stop_reason_code = "OPTIMAL"
                break

        return (pop[0], fitness_history, symmetry_history,
                balance_history, space_history, pop, stop_reason_code)

# ==============================================================================
# 4. GUI APP (Tkinter + Matplotlib)
# ==============================================================================
class SudokuDesignerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku GA Designer - Pure GA Optimization")
        self.root.geometry("1100x700")

        self.points = []

        frm_left = tk.Frame(self.root, width=650, bg="white")
        frm_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        frm_right = tk.Frame(self.root, width=450, padx=15, pady=10)
        frm_right.pack(side=tk.RIGHT, fill=tk.Y)

        self.canvas = tk.Canvas(frm_left, bg="white")
        self.canvas.pack(anchor="center", expand=True)
        self.draw_grid()

        tk.Label(frm_right, text="ตั้งค่ากติกา (จำนวนจุดพิกัด)", font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 5))

        frm_diff = tk.Frame(frm_right)
        frm_diff.pack(fill=tk.X, pady=2)

        self.diff_var = tk.StringVar(value="ปานกลาง")
        tk.Radiobutton(frm_diff, text="ง่ายมาก (8)", variable=self.diff_var, value="ง่ายมาก").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ง่าย (10)", variable=self.diff_var, value="ง่าย").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ปานกลาง (12)", variable=self.diff_var, value="ปานกลาง").pack(side=tk.LEFT)
        tk.Radiobutton(frm_diff, text="ยาก (14)", variable=self.diff_var, value="ยาก").pack(side=tk.LEFT)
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
        self.ent_elite = create_param_input(frm_col1, "Elitism (0-1):", GameConfig.DESIGN_MAINTAIN)

        self.ent_w1 = create_param_input(frm_col2, "w1 (สมมาตร):", GameConfig.WEIGHT_SYMMETRY)
        self.ent_w2 = create_param_input(frm_col2, "w2 (กระจาย):", GameConfig.WEIGHT_BALANCE)
        self.ent_w3 = create_param_input(frm_col2, "w3 (ไม่ทับ):", GameConfig.WEIGHT_SPACE)

        self.btn_run = tk.Button(frm_right, text="🚀 รันการค้นหาพิกัด (Run GA)", command=self.run_ga,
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

            w1_raw, w2_raw, w3_raw = float(self.ent_w1.get()), float(self.ent_w2.get()), float(self.ent_w3.get())
            total_w = w1_raw + w2_raw + w3_raw
            if total_w == 0:
                raise ValueError("ผลรวมของ Weight ต้องไม่เป็น 0")

            GameConfig.WEIGHT_SYMMETRY = w1_raw / total_w
            GameConfig.WEIGHT_BALANCE = w2_raw / total_w
            GameConfig.WEIGHT_SPACE = w3_raw / total_w

            self.ent_w1.delete(0, tk.END); self.ent_w1.insert(0, f"{GameConfig.WEIGHT_SYMMETRY:.2f}")
            self.ent_w2.delete(0, tk.END); self.ent_w2.insert(0, f"{GameConfig.WEIGHT_BALANCE:.2f}")
            self.ent_w3.delete(0, tk.END); self.ent_w3.insert(0, f"{GameConfig.WEIGHT_SPACE:.2f}")

            if GameConfig.DESIGN_POP_SIZE < max(3, GameConfig.TOURNAMENT_SIZE):
                return messagebox.showerror("Error", "Initial Pop ต้อง >= 3")
        except ValueError as ve:
            return messagebox.showerror("Error", f"กรุณากรอกตัวเลขให้ถูกต้อง\n{str(ve)}")

        diff = self.diff_var.get()
        if diff == "ง่ายมาก": counts = (8, 8, 8)
        elif diff == "ง่าย": counts = (10, 10, 10)
        elif diff == "ปานกลาง": counts = (12, 12, 12)
        elif diff == "ยาก": counts = (14, 14, 14)
        elif diff == "ยากมาก": counts = (16, 16, 16)
        else: counts = (12, 12, 12)

        self.lbl_status.config(text=f"กำลังรัน GA (โหมด: {diff})...", fg="blue")
        self.lbl_obj.config(text="รอผลลัพธ์...")
        self.root.update()

        start_time = time.time()

        designer = ConstraintDesignerGA(counts=counts)
        best_genome, fit_hist, sym_hist, bal_hist, spc_hist, final_pop, stop_reason_code = designer.search()

        self.points = [(best_genome[i], best_genome[i + 1]) for i in range(0, len(best_genome), 2)]

        dur = time.time() - start_time
        f_sym = best_genome.f_symmetry
        f_bal = best_genome.f_balance
        f_spc = best_genome.f_space
        final_score = best_genome.fitness.values[0]

        stopped_gen = len(fit_hist)

        reason_map = {
            "OPTIMAL": "พบคำตอบที่ดีที่สุด",
            "MAX_GEN": "ครบจำนวน Gen"
        }
        stop_reason = reason_map.get(stop_reason_code, "ไม่ทราบสาเหตุ")

        print("\n=== รันสำเร็จ! ===")
        print(f"เวลาที่ใช้: {dur:.2f} วินาที")
        print(f"หยุดที่ Gen: {stopped_gen}/{GameConfig.DESIGN_GENS} ({stop_reason_code})")
        print(f"Best Final Score: {final_score:.6f} (S={f_sym:.4f}, B={f_bal:.4f}, P={f_spc:.4f})")

        self.lbl_status.config(text=f"รันสำเร็จ! ใช้เวลา {dur:.2f} วินาที (หยุดที่ Gen {stopped_gen}/{GameConfig.DESIGN_GENS} - {stop_reason})", fg="green")
        self.lbl_obj.config(text=f"🏆 Score: {final_score:.4f} | 🔄 Sym: {f_sym:.4f} | ⚖️ Balance: {f_bal:.4f} | 🧩 No-Overlap: {f_spc:.4f}")
        self.draw_grid()
        self.update_plot(fit_hist, sym_hist, bal_hist, spc_hist)

    def update_plot(self, fit_hist, sym_hist, bal_hist, spc_hist):
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        ax.set_title("GA Evolution (Point Coordinates)", fontsize=10, fontweight='bold')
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

        pt_counts = Counter(self.points)
        for (r, c), cnt in pt_counts.items():
            cx = margin + c * cell_s + cell_s / 2
            cy = margin + r * cell_s + cell_s / 2
            rad = 16
            self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill="#3F51B5", outline="#1A237E", width=2)
            self.canvas.create_text(cx, cy, text=str(cnt), font=("Arial", 11, "bold"), fill="white")

        for i in range(size + 1):
            p = margin + i * cell_s
            w = 3 if i % sub_size == 0 else 1
            self.canvas.create_line(p, margin, p, margin + size * cell_s, width=w)
            self.canvas.create_line(margin, p, margin + size * cell_s, p, width=w)

if __name__ == "__main__":
    root = tk.Tk()
    app = SudokuDesignerGUI(root)
    root.mainloop()