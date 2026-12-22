import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import time
import random
import math
import copy
from collections import Counter
from deap import base, creator, tools

# PuLP (ILP / CBC) ใช้สร้างกระดานเฉลยใน Phase I
# ติดตั้ง:  pip install "pulp<3"   (PuLP 2.x มี CBC ติดมาในแพ็กเกจ)
try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False


# ==========================================
# ส่วนที่ 0: ตัวช่วยหาไฟล์ทรัพยากร (ไอคอน)
# ใช้ได้ทั้งตอนรันด้วย Python ปกติ และตอนแพ็กด้วย Nuitka (--onefile)
# ==========================================
def resource_path(relative_path):
    candidates = [
        os.path.dirname(os.path.abspath(__file__)),   # Nuitka onefile (โฟลเดอร์ที่แตกไฟล์) / รันปกติ
        os.path.dirname(os.path.abspath(sys.argv[0])),  # โฟลเดอร์ของตัวโปรแกรม
        os.getcwd(),
    ]
    for base_dir in candidates:
        p = os.path.join(base_dir, relative_path)
        if os.path.exists(p):
            return p
    return os.path.join(candidates[0], relative_path)


# ==========================================
# ส่วนที่ 1: การตั้งค่าคงที่ (Fix Parameters)
# ==========================================
class GameConfig:
    SIZE = 9
    SUB_SIZE = 3
    # --- MOO WEIGHTS ---
    WEIGHT_SYMMETRY = 0.3   # w_sym
    WEIGHT_BALANCE = 0.2    # w_bal
    WEIGHT_SPACE = 0.5      # w_space

# ==========================================
# ส่วนที่ 2: สร้าง Classic Sudoku
#   Phase I  : สร้างกระดานเฉลยด้วย Integer Linear Programming (PuLP + CBC)
#   Phase II : เจาะช่อง + ตรวจความเป็นคำตอบเดียวด้วย Backtracking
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


# ---------- Phase I (ILP) ----------
def solve_board_lp(time_limit=30):
    """
    สร้างกระดานเฉลย 9x9 ด้วยโมเดล ILP
      ตัวแปร  x[i][j][k] ∈ {0,1}  (=1 ถ้าช่อง (i,j) เป็นเลข k)
      สมการ (1) แต่ละแถวมีเลข k ตัวเดียว
            (2) แต่ละหลักมีเลข k ตัวเดียว
            (3) แต่ละตารางย่อย 3x3 มีเลข k ตัวเดียว
            (4) แต่ละช่องมีเลขเดียว
            (5) givens: บังคับแถวแรกเป็น permutation สุ่มของ 1-9
                เพื่อให้ได้กระดานไม่ซ้ำกันในแต่ละเกม
            (17) v_ij = sum_k k * x_ijk  แปลงกลับเป็นเลข 1-9
    คืนค่า grid 9x9 หรือ None ถ้าแก้ไม่ได้
    """
    idx = range(9)
    digits = range(1, 10)

    prob = pulp.LpProblem("Sudoku_Phase1", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (idx, idx, digits), cat=pulp.LpBinary)

    prob += 0 * x[0][0][1]          # feasibility problem (ไม่มี objective จริง)

    # (4) หนึ่งช่อง หนึ่งเลข
    for i in idx:
        for j in idx:
            prob += pulp.lpSum(x[i][j][k] for k in digits) == 1

    for k in digits:
        for i in idx:                                   # (1) แถว
            prob += pulp.lpSum(x[i][j][k] for j in idx) == 1
        for j in idx:                                   # (2) หลัก
            prob += pulp.lpSum(x[i][j][k] for i in idx) == 1
        for p in range(3):                              # (3) ตารางย่อย 3x3
            for q in range(3):
                prob += pulp.lpSum(x[3 * p + a][3 * q + b][k]
                                   for a in range(3) for b in range(3)) == 1

    # (5) givens: แถวแรกเป็น permutation สุ่ม
    perm = list(digits)
    random.shuffle(perm)
    for j in idx:
        prob += x[0][j][perm[j]] == 1

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if pulp.LpStatus[status] != "Optimal":
        return None

    # (17) แปลงไบนารีกลับเป็นตัวเลข
    grid = [[sum(k * int(round(pulp.value(x[i][j][k]))) for k in digits)
             for j in idx] for i in idx]
    return grid


# ---------- Backtracking (ใช้เป็นตัวสำรองเมื่อ PuLP/CBC ใช้งานไม่ได้) ----------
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


def build_solution_board():
    """คืน (grid, ชื่อวิธีที่ใช้) — ลอง ILP ก่อน ถ้าไม่ได้ค่อยถอยไปใช้ backtracking"""
    if PULP_AVAILABLE:
        try:
            grid = solve_board_lp()
            if grid is not None:
                return grid, "LP"
        except Exception as e:
            print("Phase I (LP) failed, falling back to backtracking:", e)

    grid = [[0] * 9 for _ in range(9)]
    solve_board(grid)
    return grid, "Backtracking"


# ---------- Phase II ----------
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
    # ---- Phase I: สร้างกระดานเฉลยด้วย LP ----
    x, method = build_solution_board()

    # ---- Phase II: เจาะช่องพร้อมตรวจ uniqueness ----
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
    return final_puzzle, x, clues_count, method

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
        # สีเทอร์โมโทนพาสเทล (จางๆ) เพื่อให้ตัวเลขที่วาดทับอ่านง่ายขึ้น
        thermo_palette = [
            "#90CAF9", "#FFCC80", "#A5D6A7", "#F8BBD0", "#CE93D8", "#80DEEA",
            "#BCAAA4", "#FFE082", "#EF9A9A", "#9FA8DA", "#80CBC4", "#B0BEC5"
        ]

        # เซลล์ที่ถูกใช้แล้วโดยกติกาประเภทใดก็ตาม ใช้ set เดียวร่วมกันเพื่อกันการทับกันข้ามประเภท
        occupied = set()
        cage_occupied = set()
        thermo_occupied = set()
        total_req_cells = 0
        idx = 0

        # -1. Pre-scan: เก็บพิกัด "จุดเริ่มต้น" ดิบของกติกาทุกตัวจาก genome ไว้ก่อน
        # (ยังไม่ขยายเป็น template/path ใดๆ) เพื่อใช้เป็นรายการเซลล์ต้องห้าม
        # ป้องกันไม่ให้กติกาที่ decode ก่อน ขยายรูปร่างไปทับจุดเริ่มต้นของกติกาอื่น
        # ที่ยังไม่ถูก decode (ไม่ว่าจะเป็น cage, thermo หรือ modulo ก็ตาม)
        all_start_points = set()

        ci = 0
        for _ in range(self.n_cages):
            if ci + 1 >= len(ind): break
            all_start_points.add((ind[ci], ind[ci + 1]))
            ci += 2

        ti = self.n_cages * 2
        for _ in range(self.n_thermos):
            if ti + 1 >= len(ind): break
            all_start_points.add((ind[ti], ind[ti + 1]))
            ti += 2

        modulo_start_idx = (self.n_cages + self.n_thermos) * 2
        mi = modulo_start_idx
        for _ in range(self.n_modulos):
            if mi + 1 >= len(ind): break
            all_start_points.add((ind[mi], ind[mi + 1]))
            mi += 2

        def blocked_cells_for(own_point):
            # เซลล์ต้องห้าม = เซลล์ที่ถูกใช้ไปแล้วจริง + จุดเริ่มต้นดิบของกติกา "อื่น" ทุกตัว
            # (ไม่รวมจุดเริ่มต้นของตัวเองที่กำลัง decode อยู่)
            return occupied | (all_start_points - {own_point})

        # 0. Decode Modulo ก่อน (จุดเดียว กินพื้นที่น้อยสุด วางให้เสร็จก่อนเพื่อกันชนกับกรง/เทอร์โม)
        # NOTE: ต้องอ่าน gene ของ modulo หลังสุดตามลำดับเดิม (cages -> thermos -> modulos)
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

            blocked = blocked_cells_for((r, c))
            template = self.pick_cage_template(r, c, blocked, rng=rng)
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
        idx = self.n_cages * 2
        for _ in range(self.n_thermos):
            if idx + 1 >= len(ind): break
            r, c = ind[idx], ind[idx + 1]
            idx += 2

            blocked = blocked_cells_for((r, c))
            path = self.run_dfs_thermo_overlap(r, c, blocked)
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
        self.root.title("monSudokuV3")
        self.root.geometry("700x880")
        self.root.configure(bg="#f4f4f4")

        self.set_window_icon()

        self.puzzle_board = None
        self.solution_board = None
        self.user_board = None
        self.is_playing = False

        self.cages = []
        self.thermos = []
        self.modulos = []
        self.hinted_cells = set()

        # --- ตัวจับเวลา ---
        self.start_time = None
        self.timer_job = None
        self.final_time = None

        self.hints_used = 0
        self.hint_limit = None  # None = ไม่จำกัด
        self.hint_limited_difficulties = {"Medium", "Difficult", "Expert"}
        self.hint_limit_count = 3

        self.difficulty_clues = {
            "Beginner": (47, 55),
            "Easy": (36, 46),
            "Medium": (32, 35),
            "Difficult": (28, 31),
            "Expert": (17, 27)
        }

        self.ga_rules_count = {
            "Beginner": (8, 8, 8),
            "Easy": (10, 10, 10),
            "Medium": (12, 12, 12),
            "Difficult": (14, 14, 14),
            "Expert": (16, 16, 16)
        }

        self.ga_settings = {
            "Beginner": {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "Easy":    {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "Medium": {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "Difficult":     {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "Expert":  {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05}
        }

        self.cell_size = 60
        self.margin = 30
        self.selected_cell = None

        self.create_ui()

    def set_window_icon(self):
        """ตั้งไอคอนหน้าต่าง/แถบงาน ใช้ app.ico (Windows) หรือ app.png เป็นตัวสำรอง"""
        # ทำให้ Windows แยกโปรแกรมนี้ออกจาก python.exe ในแถบงาน (ไอคอนจะขึ้นถูกต้อง)
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MonSudokuV3.App")
        except Exception:
            pass

        ico_path = resource_path("app.ico")
        png_path = resource_path("app.png")

        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(default=ico_path)  # default= ให้หน้าต่างย่อย (Toplevel) ใช้ไอคอนเดียวกัน
                return
            except tk.TclError as e:
                print("iconbitmap error:", e)

        if os.path.exists(png_path):
            try:
                self.app_icon = tk.PhotoImage(file=png_path)  # ต้องเก็บไว้ใน self ไม่งั้นรูปหาย
                self.root.iconphoto(True, self.app_icon)
                return
            except tk.TclError as e:
                print("iconphoto error:", e)

        print("Icon file not found:", ico_path)

    def create_ui(self):
        settings_frame = tk.Frame(self.root, bg="#f4f4f4")
        settings_frame.pack(pady=10)

        tk.Label(settings_frame, text="Game mode:", font=("Arial", 12, "bold"), bg="#f4f4f4").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.mode_var = tk.StringVar(value="Classic")
        mode_frame = tk.Frame(settings_frame, bg="#f4f4f4")
        mode_frame.grid(row=0, column=1, columnspan=2, sticky="w")
        tk.Radiobutton(mode_frame, text="Classic", variable=self.mode_var, value="Classic", bg="#f4f4f4", font=("Arial", 11)).pack(side="left", padx=5)
        tk.Radiobutton(mode_frame, text="MON Sudoku", variable=self.mode_var, value="Variant", bg="#f4f4f4", font=("Arial", 11)).pack(side="left", padx=5)

        tk.Label(settings_frame, text="Difficulty level:", font=("Arial", 12, "bold"), bg="#f4f4f4").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.diff_var = tk.StringVar(value="Medium")
        diff_menu = ttk.Combobox(settings_frame, textvariable=self.diff_var,
                                 values=list(self.difficulty_clues.keys()), state="readonly", width=15, font=("Arial", 12))
        diff_menu.grid(row=1, column=1, padx=5, pady=5, sticky="w")

        tk.Button(settings_frame, text="New Game", bg="#2E7D32", fg="white",
                  activebackground="#1B5E20", activeforeground="white",
                  font=("Arial", 11, "bold"), command=self.start_new_game,
                  width=12, relief="raised", bd=2).grid(row=1, column=2, padx=10)

        action_frame = tk.Frame(self.root, bg="#f4f4f4")
        action_frame.pack(pady=5)

        btn_font = ("Arial", 11, "bold")

        self.hint_button = tk.Button(
            action_frame, text="💡 Hint", bg="#E65100", fg="white",
            activebackground="#BF360C", activeforeground="white",
            font=btn_font, command=self.give_hint, width=12, relief="raised", bd=2)
        self.hint_button.grid(row=0, column=0, padx=6)

        tk.Button(
            action_frame, text="Give Up", bg="#C62828", fg="white",
            activebackground="#8E0000", activeforeground="white",
            font=btn_font, command=self.surrender, width=12, relief="raised", bd=2
        ).grid(row=0, column=1, padx=6)

        tk.Button(
            action_frame, text="🗑 Clear Clues (Special Rules)", bg="#263238", fg="white",
            activebackground="#000A12", activeforeground="white",
            font=btn_font, command=self.clear_clues, width=24, relief="raised", bd=2
        ).grid(row=0, column=2, padx=6)

        tk.Button(
            action_frame, text="🔑 Solution", bg="#6A1B9A", fg="white",
            activebackground="#4A148C", activeforeground="white",
            font=btn_font, command=self.ask_solution_code, width=12, relief="raised", bd=2
        ).grid(row=0, column=3, padx=6)

        self.status_label = tk.Label(self.root, text="Choose a mode and difficulty level, then press 'New Game'", font=("Arial", 11), fg="gray", bg="#f4f4f4")
        self.status_label.pack(pady=5)

        # ป้ายแสดงเวลา
        self.timer_label = tk.Label(self.root, text="⏱ Time: 00:00",
                                    font=("Arial", 13, "bold"), fg="#37474F", bg="#f4f4f4")
        self.timer_label.pack(pady=(0, 5))

        board_size = self.cell_size * 9 + 2 * self.margin
        self.canvas = tk.Canvas(self.root, width=board_size, height=board_size, bg="white", highlightthickness=2)
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Key>", self.on_key_press)

        self.draw_empty_board()

    # ================= Timer =================
    @staticmethod
    def format_time(seconds):
        seconds = int(seconds)
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def start_timer(self):
        self.stop_timer()
        self.final_time = None
        self.start_time = time.perf_counter()
        self.timer_label.config(text="⏱ Time: 00:00", fg="#37474F")
        self._tick()

    def _tick(self):
        if self.start_time is None:
            return
        elapsed = time.perf_counter() - self.start_time
        self.timer_label.config(text=f"⏱ Time: {self.format_time(elapsed)}")
        self.timer_job = self.root.after(200, self._tick)

    def stop_timer(self):
        """หยุดนับเวลา และคืนค่าเวลาที่ใช้ (วินาที) ถ้ายังไม่เริ่มคืน None"""
        if self.timer_job is not None:
            self.root.after_cancel(self.timer_job)
            self.timer_job = None
        if self.start_time is None:
            return None
        self.final_time = time.perf_counter() - self.start_time
        self.start_time = None
        self.timer_label.config(text=f"⏱ Time: {self.format_time(self.final_time)}")
        return self.final_time

    # ================= Game flow =================
    def start_new_game(self):
        if self.is_playing:
            messagebox.showwarning(
                "Game in progress",
                "A game is in progress. Solve it or press 'Give Up' before starting a new one."
            )
            return

        mode = self.mode_var.get()
        diff = self.diff_var.get()
        min_c, max_c = self.difficulty_clues[diff]
        target_clues = random.randint(min_c, max_c)

        self.status_label.config(text=f"Generating puzzle ({mode} - {diff})... please wait", fg="blue", font=("Arial", 11))
        self.timer_label.config(text="⏱ Time: 00:00", fg="#37474F")
        self.root.update()

        puzzle, solution, actual_clues, phase1_method = generate_sudoku(target_clues)
        self.puzzle_board = puzzle
        self.solution_board = solution
        self.user_board = copy.deepcopy(puzzle)
        self.hinted_cells.clear()

        self.hints_used = 0
        self.hint_limit = self.hint_limit_count if diff in self.hint_limited_difficulties else None
        self.update_hint_button_label()

        if mode == "Variant":
            rules = self.ga_rules_count[diff]
            ga_params = self.ga_settings[diff]

            if diff in ["Medium", "Difficult", "Expert"]:
                self.status_label.config(text=f"Running GA with POP={ga_params['pop_size']}, GENS={ga_params['gens']} (this may take a moment)...", fg="blue")
            else:
                self.status_label.config(text="Searching and evaluating start points with GA... please wait", fg="blue")
            self.root.update()

            designer = ConstraintDesignerGA(self.solution_board, rules, ga_params)
            best_genome = designer.search()

            self.status_label.config(text="Decoding coordinates into rules... please wait", fg="blue")
            self.root.update()
            self.cages, self.thermos, self.modulos = designer.decode(best_genome)
        else:
            self.cages, self.thermos, self.modulos = [], [], []

        # สร้างกระดานเสร็จแล้ว แต่ยังซ่อนโจทย์ไว้ก่อน จนกว่าผู้เล่นจะกด "พร้อม"
        self.is_playing = False
        self.selected_cell = None
        self.draw_empty_board()
        self.status_label.config(text="Puzzle generated. Press 'Ready' to start",
                                 fg="blue", font=("Arial", 11))
        self.root.update()

        self.ask_ready()   # รอจนผู้เล่นกดพร้อม

        self.is_playing = True
        self.status_label.config(
            text=f"Game started! Level: {diff} ({actual_clues} clues)",
            fg="green", font=("Arial", 11))
        self.render_board()
        self.canvas.focus_set()
        self.start_timer()   # เริ่มจับเวลาหลังผู้เล่นกดพร้อม

    def ask_ready(self):
        """หน้าต่างถามว่าพร้อมไหม — ต้องกดปุ่มพร้อมเท่านั้นถึงจะผ่านไปได้"""
        win = tk.Toplevel(self.root)
        win.title("Are you ready?")
        win.configure(bg="#f4f4f4")
        win.resizable(False, False)
        win.transient(self.root)
        win.protocol("WM_DELETE_WINDOW", lambda: None)  # ปิดด้วยปุ่ม X ไม่ได้

        tk.Label(win, text="🧩 The puzzle is ready!", font=("Arial", 14, "bold"),
                 bg="#f4f4f4").pack(padx=40, pady=(25, 5))
        tk.Label(win, text="Press 'Ready' to reveal the puzzle and start the timer",
                 font=("Arial", 11), bg="#f4f4f4", fg="#455A64").pack(padx=30, pady=5)

        btn = tk.Button(win, text="✅ Ready", bg="#2E7D32", fg="white",
                        activebackground="#1B5E20", activeforeground="white",
                        font=("Arial", 12, "bold"), width=14, relief="raised", bd=2,
                        command=win.destroy)
        btn.pack(pady=(10, 25))
        btn.focus_set()
        win.bind("<Return>", lambda e: win.destroy())

        # จัดหน้าต่างให้อยู่กลางหน้าต่างหลัก
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 2
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

        win.grab_set()
        self.root.wait_window(win)

    def give_hint(self):
        if not self.is_playing: return

        if self.hint_limit is not None and self.hints_used >= self.hint_limit:
            messagebox.showinfo(
                "No hints left",
                f"This level allows {self.hint_limit} hints, and you have used them all."
            )
            return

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
            self.hints_used += 1
            self.update_hint_button_label()
            self.render_board()
            self.check_win()

    def update_hint_button_label(self):
        if self.hint_limit is None:
            self.hint_button.config(text="💡 Hint")
        else:
            remaining = max(0, self.hint_limit - self.hints_used)
            self.hint_button.config(text=f"💡 Hint ({remaining}/{self.hint_limit})")

    def surrender(self):
        if not self.is_playing: return
        self.is_playing = False
        self.stop_timer()   # หยุดเวลาเมื่อGive Up
        self.user_board = copy.deepcopy(self.solution_board)
        self.selected_cell = None
        self.status_label.config(text="You gave up! Here is the solution", fg="red")
        self.render_board()

    def clear_clues(self):
        if not self.is_playing: return
        confirm = messagebox.askyesno("Confirm clue removal", "Remove the clues in cells covered by special rules?")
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
            self.status_label.config(text=f"Removed {cleared_count} clues from special-rule cells!", fg="#E65100")
            self.render_board()

    def ask_solution_code(self):
        if self.solution_board is None:
            messagebox.showwarning("No game yet", "Start a new game before viewing the solution.")
            return

        code_win = tk.Toplevel(self.root)
        code_win.title("Enter the code to view the solution")
        code_win.configure(bg="#f4f4f4")
        code_win.resizable(False, False)
        code_win.transient(self.root)
        code_win.grab_set()

        tk.Label(code_win, text="🔒 Enter the code to view the solution", font=("Arial", 12, "bold"),
                 bg="#f4f4f4").pack(padx=20, pady=(20, 10))

        code_var = tk.StringVar()
        entry = tk.Entry(code_win, textvariable=code_var, show="•", font=("Arial", 14),
                          justify="center", width=16)
        entry.pack(padx=20, pady=5)
        entry.focus_set()

        def submit(event=None):
            if code_var.get().strip() == "6640203094":
                code_win.destroy()
                self.show_solution_popup()
            else:
                messagebox.showerror("Incorrect code", "The code is incorrect. Please try again.", parent=code_win)
                code_var.set("")
                entry.focus_set()

        entry.bind("<Return>", submit)

        btn_frame = tk.Frame(code_win, bg="#f4f4f4")
        btn_frame.pack(pady=(5, 20))
        tk.Button(btn_frame, text="OK", bg="#2E7D32", fg="white",
                  activebackground="#1B5E20", activeforeground="white",
                  font=("Arial", 11, "bold"), command=submit, width=10,
                  relief="raised", bd=2).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Cancel", bg="#616161", fg="white",
                  activebackground="#424242", activeforeground="white",
                  font=("Arial", 11, "bold"), command=code_win.destroy, width=10,
                  relief="raised", bd=2).pack(side="left", padx=5)

    def show_solution_popup(self):
        if self.solution_board is None:
            return

        sol_win = tk.Toplevel(self.root)
        sol_win.title("Puzzle Solution")
        sol_win.configure(bg="white")
        sol_win.resizable(False, False)
        sol_win.transient(self.root)

        cell = 42
        margin = 15
        board_px = cell * 9 + 2 * margin

        tk.Label(sol_win, text="Complete Solution", font=("Arial", 13, "bold"),
                 bg="white", fg="#4A148C").pack(pady=(15, 5))

        canvas = tk.Canvas(sol_win, width=board_px, height=board_px, bg="white", highlightthickness=1)
        canvas.pack(padx=15, pady=10)

        for i in range(10):
            w = 3 if i % 3 == 0 else 1
            canvas.create_line(margin + i * cell, margin, margin + i * cell, margin + 9 * cell, width=w)
            canvas.create_line(margin, margin + i * cell, margin + 9 * cell, margin + i * cell, width=w)

        for r in range(9):
            for c in range(9):
                val = self.solution_board[r][c]
                x, y = margin + c * cell + cell / 2, margin + r * cell + cell / 2
                is_given = (self.puzzle_board[r][c] != 0)
                color = "#212121" if is_given else "#7B1FA2"
                canvas.create_text(x, y, text=str(val), font=("Arial", 18, "bold"), fill=color)

        tk.Button(sol_win, text="Close", bg="#263238", fg="white",
                  activebackground="#000A12", activeforeground="white",
                  font=("Arial", 11, "bold"), command=sol_win.destroy, width=14,
                  relief="raised", bd=2).pack(pady=(0, 15))

    def check_win(self):
        if not self.is_playing: return

        # ยังมีช่องว่าง = ยังเล่นไม่ครบ ไม่ต้องตรวจ
        for r in range(9):
            for c in range(9):
                if self.user_board[r][c] == 0:
                    return

        # วางครบแล้ว แต่ไม่ตรงเฉลย -> แจ้งเตือนให้ลองวางใหม่
        for r in range(9):
            for c in range(9):
                if self.user_board[r][c] != self.solution_board[r][c]:
                    self.status_label.config(text="❌ Not correct yet. Try again",
                                             fg="#C62828", font=("Arial", 11))
                    messagebox.showwarning("Not correct", "Not correct yet. Please try again.")
                    # กด OK แล้ว ลบข้อความสีแดงออก (ใช้ช่องว่างเพื่อให้เลย์เอาต์ไม่ขยับ)
                    self.status_label.config(text=" ", fg="gray")
                    self.canvas.focus_set()
                    return

        # ถูกต้องทั้งหมด
        self.is_playing = False
        self.selected_cell = None
        elapsed = self.stop_timer()
        time_text = self.format_time(elapsed) if elapsed is not None else "-"
        self.status_label.config(text=f"🎉 Solved! Time: {time_text} 🎉",
                                 fg="#4CAF50", font=("Arial", 14, "bold"))
        self.render_board()
        messagebox.showinfo("You win!", f"Congratulations, you did it!\nYour time: {time_text}")

    # ================= Interaction =================
    def on_click(self, event):
        self.canvas.focus_set()
        if not self.is_playing: return
        c = int((event.x - self.margin) // self.cell_size)
        r = int((event.y - self.margin) // self.cell_size)
        if 0 <= r < 9 and 0 <= c < 9:
            self.selected_cell = (r, c)
            self.render_board()

    def on_key_press(self, event):
        if not self.is_playing: return

        # ปุ่มลูกศร: เลื่อนช่องที่เลือก (เลื่อนผ่านช่องโจทย์ได้ด้วย)
        arrow_moves = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
        if event.keysym in arrow_moves:
            dr, dc = arrow_moves[event.keysym]
            if self.selected_cell is None:
                self.selected_cell = (0, 0)
            else:
                r, c = self.selected_cell
                self.selected_cell = (max(0, min(8, r + dr)), max(0, min(8, c + dc)))
            self.render_board()
            return "break"

        if not self.selected_cell: return
        r, c = self.selected_cell
        if self.puzzle_board[r][c] != 0: return

        if event.char and event.char in "123456789":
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

        # 1. วาดเส้นขอบกรง (วาดเฉพาะขอบ "รอบนอก" ของกรงแต่ละอัน
        #    ขอบระหว่างเซลล์ที่อยู่กรงเดียวกันจะไม่ถูกวาด ทำให้ดูเชื่อมเป็นก้อนเดียว
        #    ส่วนขอบที่ติดกับกรงอื่น/เซลล์ปกติ จะยังคงถูกวาดเสมอ แม้จะติดกันก็ตาม)
        cage_inset = 4
        for t, path, col in self.cages:
            cage_cells = set(path)
            for r, c in path:
                x1, y1 = m + c * s + cage_inset, m + r * s + cage_inset
                x2, y2 = m + (c + 1) * s - cage_inset, m + (r + 1) * s - cage_inset

                if (r - 1, c) not in cage_cells:  # ขอบบน
                    self.canvas.create_line(x1, y1, x2, y1, fill=col, width=3, dash=(5, 3))
                if (r + 1, c) not in cage_cells:  # ขอบล่าง
                    self.canvas.create_line(x1, y2, x2, y2, fill=col, width=3, dash=(5, 3))
                if (r, c - 1) not in cage_cells:  # ขอบซ้าย
                    self.canvas.create_line(x1, y1, x1, y2, fill=col, width=3, dash=(5, 3))
                if (r, c + 1) not in cage_cells:  # ขอบขวา
                    self.canvas.create_line(x2, y1, x2, y2, fill=col, width=3, dash=(5, 3))

        # 2. วาดเส้นและกระเปาะ Thermo (สีพาสเทลจาก thermo_palette)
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
                            color = "#0D47A1"  # น้ำเงินเข้มขึ้น อ่านง่ายบนเส้นเทอร์โมสีพาสเทล
                            font_w = "normal"

                        tx, ty = m + c * s + s / 2, m + r * s + s / 2
                        self.canvas.create_text(tx, ty, text=str(val), font=("Arial", 22, font_w), fill="white")
                        self.canvas.create_text(tx-1, ty-1, text=str(val), font=("Arial", 22, font_w), fill=color)

if __name__ == "__main__":
    root = tk.Tk()
    app = PlayableSudokuApp(root)
    root.mainloop()