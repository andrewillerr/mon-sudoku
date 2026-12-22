import tkinter as tk
from tkinter import ttk, messagebox
import random
import math
import copy
from collections import Counter
from deap import base, creator, tools

# ==========================================
# ส่วนที่ 1: การตั้งค่าคงที่ (Fix Parameters)
# ==========================================
class GameConfig:
    SIZE = 9
    SUB_SIZE = 3
    # --- MOO WEIGHTS ---
    WEIGHT_SYMMETRY = 0.2   # w_sym
    WEIGHT_BALANCE = 0.3    # w_bal
    WEIGHT_SPACE = 0.5      # w_space

# ==========================================
# ส่วนที่ 2: ขั้นตอนวิธีสร้าง Classic Sudoku
# ==========================================
def is_valid(board, r, c, num):
    for i in range(9):
        if board[r][i] == num or board[i][c] == num:
            return False
    start_r, start_c = 3 * (r // 3), 3 * (c // 3)
    for i in range(3):
        for j in range(3):
            if board[start_r + i][start_c + j] == num:
                return False
    return True

def solve_board(board):
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                nums = list(range(1, 10))
                random.shuffle(nums)
                for num in nums:
                    if is_valid(board, r, c, num):
                        board[r][c] = num
                        if solve_board(board):
                            return True
                        board[r][c] = 0
                return False
    return True

def count_solutions(board, t):
    if t[0] > 1: return t
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                for num in range(1, 10):
                    if is_valid(board, r, c, num):
                        board[r][c] = num
                        count_solutions(board, t)
                        board[r][c] = 0
                return t
    t[0] += 1
    return t

def generate_sudoku(difficulty_clues):
    x = [[0] * 9 for _ in range(9)]
    solve_board(x)

    z = [[1] * 9 for _ in range(9)]
    y = [[1] * 9 for _ in range(9)]

    positions = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(positions)

    clues_count = 81
    for i, j in positions:
        if clues_count <= difficulty_clues: break
        z[i][j] = 0
        temp_puzzle = [[x[r][c] if z[r][c] == 1 else 0 for c in range(9)] for r in range(9)]
        t = [0]
        count_solutions(temp_puzzle, t)

        if t[0] > 1: z[i][j] = 1
        elif t[0] == 1:
            y[i][j] = z[i][j]
            clues_count -= 1

    final_puzzle = [[x[r][c] if y[r][c] == 1 else 0 for c in range(9)] for r in range(9)]
    return final_puzzle, x, clues_count

# ==========================================
# ส่วนที่ 3: GA สำหรับออกแบบกฎพิเศษ
# แก้ไข: ป้องกันไม่ให้ cage / thermo / modulo ทับกัน
# ==========================================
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

    def pick_cage_template(self, r, c, blocked_cells, rng=random):
        """blocked_cells = เซลล์ที่ถูกใช้แล้วโดย cage อื่น, thermo, หรือ modulo ทั้งหมด"""
        order = list(range(len(self.cage_templates)))
        rng.shuffle(order)
        for t_idx in order:
            template = self.cage_templates[t_idx]
            cells = [(r + dr, c + dc) for dr, dc in template]

            in_bounds = all(0 <= nr < self.size and 0 <= nc < self.size for nr, nc in cells)
            no_overlap = all((nr, nc) not in blocked_cells for nr, nc in cells)

            if in_bounds and no_overlap:
                return template

        if 0 <= r < self.size and 0 <= c < self.size and (r, c) not in blocked_cells:
            return [(0, 0)]
        return []

    def run_dfs_thermo_overlap(self, r, c, blocked_cells, max_len=9):
        """blocked_cells = เซลล์ที่ถูกใช้แล้วโดย thermo อื่น, cage, หรือ modulo ทั้งหมด"""
        if (r, c) in blocked_cells:
            return []

        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, 1), (1, 1), (-1, -1), (1, -1)
        ]
        memo = {}

        def longest_from(cr, cc, path_visited):
            if (cr, cc) in memo:
                return memo[(cr, cc)]

            best_next = []
            for dr, dc in directions:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if (self.grid[nr][nc] > self.grid[cr][cc] and
                        (nr, nc) not in blocked_cells and
                        (nr, nc) not in path_visited):

                        sub_path = longest_from(nr, nc, path_visited | {(nr, nc)})
                        if len(sub_path) > len(best_next):
                            best_next = sub_path

            result = [(cr, cc)] + best_next
            if len(result) > max_len:
                result = result[:max_len]
            memo[(cr, cc)] = result
            return result

        return longest_from(r, c, {(r, c)})

    def decode(self, ind, for_eval=False):
        ind_seed = hash(tuple(ind))
        rng = random.Random(ind_seed)

        cages, thermos, modulos = [], [], []
        cage_palette = ["#D32F2F", "#1976D2", "#388E3C", "#FBC02D", "#8E24AA", "#F57C00", "#0288D1", "#7CB342", "#C2185B", "#512DA8", "#0097A6", "#E64A19"]
        thermo_palette = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4", "#8D6E63", "#FFEB3B", "#F44336", "#3F51B5", "#009688", "#795548"]

        # เซลล์ที่ถูกใช้แล้วโดยกติกาประเภทใดก็ตาม ใช้ set เดียวร่วมกันเพื่อกันการทับกันข้ามประเภท
        occupied = set()
        cage_occupied = set()
        thermo_occupied = set()
        total_req_cells = 0
        idx = 0

        # 0. Decode Modulo ก่อน (จุดเดียว กินพื้นที่น้อยสุด วางให้เสร็จก่อนเพื่อกันชนกับกรง/เทอร์โม)
        # NOTE: ต้องอ่าน gene ของ modulo หลังสุดตามลำดับเดิม (cages -> thermos -> modulos)
        # ดังนั้นคำนวณตำแหน่ง index ของ modulo section ล่วงหน้า
        modulo_start_idx = (self.n_cages + self.n_thermos) * 2
        m_idx = modulo_start_idx
        for _ in range(self.n_modulos):
            if m_idx + 1 >= len(ind):
                break
            r, c = ind[m_idx], ind[m_idx + 1]
            m_idx += 2
            if (r, c) in occupied:
                continue  # เซลล์นี้ถูกใช้แล้ว ข้าม modulo นี้ไป
            occupied.add((r, c))
            modulos.append(((r, c), (2, self.grid[r][c] % 2)))
            total_req_cells += 1

        # 1. Decode Cages
        placed_cages = []
        for _ in range(self.n_cages):
            if idx + 1 >= len(ind): break
            r, c = ind[idx], ind[idx + 1]
            idx += 2

            template = self.pick_cage_template(r, c, occupied, rng=rng)
            if not template: continue

            current_cage = []
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                current_cage.append((nr, nc))
                cage_occupied.add((nr, nc))
                occupied.add((nr, nc))

            total_req_cells += len(template)
            if current_cage:
                s = sum(self.grid[x][y] for x, y in current_cage)
                expanded_area = {(cr+dr, cc+dc) for cr, cc in current_cage for dr in (-1,0,1) for dc in (-1,0,1)}
                used_colors = {p_col for p_path, p_col in placed_cages if any(pc in expanded_area for pc in p_path)}
                avail_colors = [col for col in cage_palette if col not in used_colors]
                chosen_col = avail_colors[0] if avail_colors else rng.choice(cage_palette)

                placed_cages.append((current_cage, chosen_col))
                cages.append((s, current_cage, chosen_col))

        # 2. Decode Thermos
        placed_thermos = []
        thermo_starts = set()
        temp_idx = self.n_cages * 2
        for _ in range(self.n_thermos):
            if temp_idx + 1 >= len(ind): break
            tr, tc = ind[temp_idx], ind[temp_idx + 1]
            thermo_starts.add((tr, tc))
            temp_idx += 2

        idx = self.n_cages * 2
        for _ in range(self.n_thermos):
            if idx + 1 >= len(ind): break
            r, c = ind[idx], ind[idx + 1]
            idx += 2

            path = self.run_dfs_thermo_overlap(r, c, occupied)
            if not path: continue

            for pr, pc in path:
                thermo_occupied.add((pr, pc))
                occupied.add((pr, pc))

            expanded_area = {(cr+dr, cc+dc) for cr, cc in path for dr in (-1,0,1) for dc in (-1,0,1)}
            used_colors = {p_col for p_path, p_col in placed_thermos if any(pc in expanded_area for pc in p_path)}
            avail_colors = [col for col in thermo_palette if col not in used_colors]
            chosen_col = avail_colors[0] if avail_colors else rng.choice(thermo_palette)

            placed_thermos.append((path, chosen_col))
            thermos.append((path, chosen_col))
            total_req_cells += len(path)

        if for_eval:
            total_unique = len(occupied)
            return cages, thermos, modulos, total_unique, total_req_cells

        return cages, thermos, modulos

    def eval_layout(self, ind):
        sub = int(math.sqrt(self.size))
        counts = [0] * self.size
        unique_points = set()
        points = []
        total_rules = len(ind) // 2

        if total_rules == 0: return (0.0,)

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

        w1 = GameConfig.WEIGHT_SYMMETRY
        w2 = GameConfig.WEIGHT_BALANCE
        w3 = GameConfig.WEIGHT_SPACE
        fitness = (w1 * f_symmetry) + (w2 * f_balance) + (w3 * f_overlap)
        return (fitness,)


class ConstraintDesignerGA(ConstraintDesignerBase):
    def __init__(self, base_grid, counts, ga_params, size=9):
        super().__init__(base_grid, counts, size)
        self.ga_params = ga_params

        if not hasattr(creator, "DesignFitnessMax"):
            creator.create("DesignFitnessMax", base.Fitness, weights=(1.0,))
            creator.create("DesignIndividual", list, fitness=creator.DesignFitnessMax)

        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_coord", random.randint, 0, self.size - 1)
        self.toolbox.register("individual", tools.initRepeat, creator.DesignIndividual, self.toolbox.attr_coord, n=self.gene_len)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self.eval_layout)
        self.toolbox.register("mate", tools.cxTwoPoint)

        self.toolbox.register("mutate", tools.mutUniformInt, low=0, up=self.size-1, indpb=self.ga_params["mut_rate"])
        self.toolbox.register("select", tools.selTournament, tournsize=3)

    def search(self):
        if self.total_items == 0: return self.toolbox.individual()

        pop_size = self.ga_params["pop_size"]
        gens = self.ga_params["gens"]
        cx_rate = self.ga_params["cx_rate"]
        mut_rate = self.ga_params["mut_rate"]
        maintain = self.ga_params["maintain"]

        pop = self.toolbox.population(n=pop_size)
        fits = list(map(self.toolbox.evaluate, pop))
        for ind, fit in zip(pop, fits): ind.fitness.values = fit

        for g in range(gens):
            offspring = list(map(self.toolbox.clone, self.toolbox.select(pop, len(pop))))
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < cx_rate:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values, child2.fitness.values

            for mutant in offspring:
                if random.random() < mut_rate:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fits = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fits): ind.fitness.values = fit

            pop.sort(key=lambda x: x.fitness.values[0], reverse=True)
            elite_count = int(pop_size * maintain)
            if elite_count > 0:
                pop[:] = pop[:elite_count] + offspring[:(pop_size - elite_count)]
            else:
                pop[:] = offspring

            if pop[0].fitness.values[0] >= 1.0:
                break

        return tools.selBest(pop, 1)[0]


# ==========================================
# ส่วนที่ 4: GUI ของเกม
# ==========================================
class PlayableSudokuApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Sudoku (Classic & Variant)")
        self.root.geometry("650x850")
        self.root.configure(bg="#f4f4f4")

        self.puzzle_board = None
        self.solution_board = None
        self.user_board = None
        self.is_playing = False

        self.cages = []
        self.thermos = []
        self.modulos = []
        self.hinted_cells = set()

        self.difficulty_clues = {
            "ง่ายมาก": (47, 55),
            "ง่าย": (36, 46),
            "ปานกลาง": (32, 35),
            "ยาก": (28, 31),
            "ยากมาก": (17, 27)
        }

        self.ga_rules_count = {
            "ง่ายมาก": (8, 8, 8),
            "ง่าย": (10, 10, 10),
            "ปานกลาง": (12, 12, 12),
            "ยาก": (14, 14, 14),
            "ยากมาก": (16, 16, 16)
        }

        self.ga_settings = {
            "ง่ายมาก": {"pop_size": 500, "gens": 1000, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ง่าย":    {"pop_size": 500, "gens": 1000, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ปานกลาง": {"pop_size": 500, "gens": 1000, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ยาก":     {"pop_size": 500, "gens": 1000, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ยากมาก":  {"pop_size": 500, "gens": 1000, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05}
        }

        self.cell_size = 60
        self.margin = 30
        self.selected_cell = None

        self.create_ui()

    def create_ui(self):
        settings_frame = tk.Frame(self.root, bg="#f4f4f4")
        settings_frame.pack(pady=10)

        tk.Label(settings_frame, text="โหมดเกม:", font=("Arial", 12, "bold"), bg="#f4f4f4").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.mode_var = tk.StringVar(value="Classic")
        mode_frame = tk.Frame(settings_frame, bg="#f4f4f4")
        mode_frame.grid(row=0, column=1, columnspan=2, sticky="w")
        tk.Radiobutton(mode_frame, text="คลาสสิค (ไม่มีกติกาพิเศษ)", variable=self.mode_var, value="Classic", bg="#f4f4f4", font=("Arial", 11)).pack(side="left", padx=5)
        tk.Radiobutton(mode_frame, text="วาเรียนท์ (มีกติกาจาก GA)", variable=self.mode_var, value="Variant", bg="#f4f4f4", font=("Arial", 11)).pack(side="left", padx=5)

        tk.Label(settings_frame, text="ระดับความยาก:", font=("Arial", 12, "bold"), bg="#f4f4f4").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.diff_var = tk.StringVar(value="ปานกลาง")
        diff_menu = ttk.Combobox(settings_frame, textvariable=self.diff_var,
                                 values=list(self.difficulty_clues.keys()), state="readonly", width=15, font=("Arial", 12))
        diff_menu.grid(row=1, column=1, padx=5, pady=5, sticky="w")

        tk.Button(settings_frame, text="เริ่มเกมใหม่", bg="#4CAF50", fg="white", font=("Arial", 11, "bold"),
                  command=self.start_new_game, width=12).grid(row=1, column=2, padx=10)

        action_frame = tk.Frame(self.root, bg="#f4f4f4")
        action_frame.pack(pady=5)

        tk.Button(action_frame, text="💡 ขอคำใบ้", bg="#FF9800", fg="white", font=("Arial", 11),
                  command=self.give_hint, width=12).grid(row=0, column=0, padx=10)
        tk.Button(action_frame, text="🏳️ ยอมแพ้", bg="#F44336", fg="white", font=("Arial", 11),
                  command=self.surrender, width=12).grid(row=0, column=1, padx=10)
        tk.Button(action_frame, text="🗑️ ลบตัวเลข (บนกติกาพิเศษ)", bg="#607D8B", fg="white", font=("Arial", 11),
                  command=self.clear_clues, width=22).grid(row=0, column=2, padx=10)

        self.status_label = tk.Label(self.root, text="กรุณาเลือกโหมด/ระดับความยาก และกด 'เริ่มเกมใหม่'", font=("Arial", 11), fg="gray", bg="#f4f4f4")
        self.status_label.pack(pady=5)

        board_size = self.cell_size * 9 + 2 * self.margin
        self.canvas = tk.Canvas(self.root, width=board_size, height=board_size, bg="white", highlightthickness=2)
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Key>", self.on_key_press)

        self.draw_empty_board()

    def start_new_game(self):
        mode = self.mode_var.get()
        diff = self.diff_var.get()
        min_c, max_c = self.difficulty_clues[diff]
        target_clues = random.randint(min_c, max_c)

        self.status_label.config(text=f"กำลังสร้างกระดาน ({mode} - {diff})... โปรดรอ", fg="blue")
        self.root.update()

        puzzle, solution, actual_clues = generate_sudoku(target_clues)
        self.puzzle_board = puzzle
        self.solution_board = solution
        self.user_board = copy.deepcopy(puzzle)
        self.hinted_cells.clear()

        if mode == "Variant":
            rules = self.ga_rules_count[diff]
            ga_params = self.ga_settings[diff]

            if diff in ["ปานกลาง", "ยาก", "ยากมาก"]:
                self.status_label.config(text=f"รัน GA ด้วย POP={ga_params['pop_size']}, GENS={ga_params['gens']} (อาจใช้เวลาสักครู่)...", fg="blue")
            else:
                self.status_label.config(text="กำลังค้นหาจุดเริ่มต้นและประเมินผลด้วย GA... โปรดรอสักครู่", fg="blue")
            self.root.update()

            designer = ConstraintDesignerGA(self.solution_board, rules, ga_params)
            best_genome = designer.search()

            self.status_label.config(text="กำลัง Decode เพื่อแปลงพิกัดเป็นกติกา... โปรดรอสักครู่", fg="blue")
            self.root.update()
            self.cages, self.thermos, self.modulos = designer.decode(best_genome)
        else:
            self.cages, self.thermos, self.modulos = [], [], []

        self.is_playing = True
        self.selected_cell = None
        self.status_label.config(text=f"เกมเริ่มแล้ว! โหมด {mode} ระดับ {diff} (มี {actual_clues} ตัวเลข)", fg="green")
        self.render_board()

    def give_hint(self):
        if not self.is_playing: return
        empty_or_wrong = []
        for r in range(9):
            for c in range(9):
                if self.puzzle_board[r][c] == 0:
                    if self.user_board[r][c] != self.solution_board[r][c]:
                        empty_or_wrong.append((r, c))

        if empty_or_wrong:
            r, c = random.choice(empty_or_wrong)
            self.user_board[r][c] = self.solution_board[r][c]
            self.hinted_cells.add((r, c))
            self.render_board()
            self.check_win()

    def surrender(self):
        if not self.is_playing: return
        self.is_playing = False
        self.user_board = copy.deepcopy(self.solution_board)
        self.selected_cell = None
        self.status_label.config(text="คุณยอมแพ้แล้ว! นี่คือเฉลย", fg="red")
        self.render_board()

    def clear_clues(self):
        if not self.is_playing: return
        confirm = messagebox.askyesno("ยืนยันการลบคำใบ้", "คุณต้องการลบตัวเลขคำใบ้ เฉพาะจุดที่มีกติกาพิเศษทับอยู่ใช่หรือไม่?")
        if confirm:
            special_rule_cells = set()
            for _, path, _ in self.cages:
                for r, c in path: special_rule_cells.add((r, c))
            for path, _ in self.thermos:
                for r, c in path: special_rule_cells.add((r, c))
            for (r, c), _ in self.modulos:
                special_rule_cells.add((r, c))

            cleared_count = 0
            for r in range(9):
                for c in range(9):
                    if (r, c) in special_rule_cells:
                        if self.puzzle_board[r][c] != 0:
                            self.puzzle_board[r][c] = 0
                            self.user_board[r][c] = 0
                            self.hinted_cells.discard((r, c))
                            cleared_count += 1

            self.selected_cell = None
            self.status_label.config(text=f"ลบคำใบ้บนกติกาพิเศษสำเร็จ (ลบไป {cleared_count} ตัวเลข)!", fg="#E65100")
            self.render_board()

    def check_win(self):
        if not self.is_playing: return
        for r in range(9):
            for c in range(9):
                if self.user_board[r][c] != self.solution_board[r][c]:
                    return
        self.is_playing = False
        self.selected_cell = None
        self.status_label.config(text="🎉 ยินดีด้วย! คุณแก้ปริศนาสำเร็จ! 🎉", fg="#4CAF50", font=("Arial", 14, "bold"))
        self.render_board()
        messagebox.showinfo("ชนะแล้ว!", "ยินดีด้วย คุณทำสำเร็จ!")

    # ================= Interaction =================
    def on_click(self, event):
        if not self.is_playing: return
        c = int((event.x - self.margin) // self.cell_size)
        r = int((event.y - self.margin) // self.cell_size)
        if 0 <= r < 9 and 0 <= c < 9:
            self.selected_cell = (r, c)
            self.render_board()

    def on_key_press(self, event):
        if not self.is_playing or not self.selected_cell: return
        r, c = self.selected_cell
        if self.puzzle_board[r][c] != 0: return

        if event.char in "123456789":
            self.user_board[r][c] = int(event.char)
            self.hinted_cells.discard((r, c))
            self.render_board()
            self.check_win()
        elif event.keysym in ["BackSpace", "Delete"]:
            self.user_board[r][c] = 0
            self.hinted_cells.discard((r, c))
            self.render_board()

    # ================= Rendering =================
    def draw_empty_board(self):
        self.canvas.delete("all")
        s = self.cell_size
        m = self.margin
        for i in range(10):
            w = 3 if i % 3 == 0 else 1
            self.canvas.create_line(m + i * s, m, m + i * s, m + 9 * s, width=w)
            self.canvas.create_line(m, m + i * s, m + 9 * s, m + i * s, width=w)

    def render_board(self):
        self.canvas.delete("all")
        s = self.cell_size
        m = self.margin

        if self.selected_cell:
            r, c = self.selected_cell
            self.canvas.create_rectangle(m + c * s, m + r * s, m + (c+1) * s, m + (r+1) * s, fill="#FFFF99", outline="")

        # 1. วาดเส้นขอบกรง
        cell_drawn_count = Counter()
        for t, path, col in self.cages:
            for r, c in path:
                inset = 3 + (cell_drawn_count[(r, c)] * 5)
                cell_drawn_count[(r, c)] += 1
                x, y = m + c * s + inset, m + r * s + inset
                x2, y2 = m + (c + 1) * s - inset, m + (r + 1) * s - inset
                self.canvas.create_rectangle(x, y, x2, y2, fill="", outline=col, width=3, dash=(5, 3))

        # 2. วาดเส้นและกระเปาะ Thermo
        for path, t_color in self.thermos:
            pts = []
            for r, c in path: pts.extend([m + c * s + s / 2, m + r * s + s / 2])
            if len(pts) >= 4:
                self.canvas.create_line(pts, fill=t_color, width=12, capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path:
                r0, c0 = path[0]
                bx, by = m + c0 * s + s / 2, m + r0 * s + s / 2
                self.canvas.create_oval(bx - 14, by - 14, bx + 14, by + 14, fill=t_color, outline=t_color)

        # 3. ตีเส้นตารางกระดานหลัก
        for i in range(10):
            w = 3 if i % 3 == 0 else 1
            self.canvas.create_line(m + i * s, m, m + i * s, m + 9 * s, width=w)
            self.canvas.create_line(m, m + i * s, m + 9 * s, m + i * s, width=w)

        # 4. วาดข้อความผลรวมกรง
        cage_counts = Counter()
        for t, path, col in self.cages:
            if path:
                r0, c0 = path[0]
                offset_y = cage_counts[(r0, c0)] * 14
                cage_counts[(r0, c0)] += 1
                cx, cy = m + c0 * s + 4, m + r0 * s + 4 + offset_y
                self.canvas.create_rectangle(cx-1, cy-1, cx+15, cy+13, fill="white", outline="")
                self.canvas.create_text(cx+1, cy+1, text=str(t), anchor="nw", font=("Arial", 9, "bold"), fill=col)

        # 5. วาดวงกลม Modulo
        mod_counts = Counter()
        for (r, c), (div, rem) in self.modulos:
            offset_y = mod_counts[(r, c)] * 18
            mod_counts[(r, c)] += 1
            x, y = m + c * s, m + r * s
            ox1, oy1 = x + s - 18, y + 4 + offset_y
            ox2, oy2 = x + s - 4, y + 18 + offset_y
            self.canvas.create_oval(ox1, oy1, ox2, oy2, fill="#E0E0E0", outline="#666")
            txt = "O" if rem == 1 else "E"
            self.canvas.create_text((ox1+ox2)/2, (oy1+oy2)/2, text=txt, font=("Arial", 8, "bold"), fill="#222")

        # 6. วาดตัวเลขบนกระดาน
        if self.user_board:
            for r in range(9):
                for c in range(9):
                    val = self.user_board[r][c]
                    if val != 0:
                        is_clue = (self.puzzle_board[r][c] != 0)
                        if is_clue:
                            color = "black"
                            font_w = "bold"
                        elif (r, c) in self.hinted_cells:
                            color = "#0000FF"
                            font_w = "bold"
                        else:
                            color = "#1565C0"
                            font_w = "normal"

                        tx, ty = m + c * s + s / 2, m + r * s + s / 2
                        self.canvas.create_text(tx, ty, text=str(val), font=("Arial", 22, font_w), fill="white")
                        self.canvas.create_text(tx-1, ty-1, text=str(val), font=("Arial", 22, font_w), fill=color)

if __name__ == "__main__":
    root = tk.Tk()
    app = PlayableSudokuApp(root)
    root.mainloop()