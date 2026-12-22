import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import random
import math
import copy
from collections import Counter
from deap import base, creator, tools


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
# ส่วนที่ 4: GUI ของเกม (ดีไซน์ใหม่)
# แทนที่ "ส่วนที่ 4" เดิมทั้งหมดด้วยไฟล์นี้ (ส่วน 0-3 ไม่ต้องแก้)
# ต้องมี import เดิมครบ: os, tkinter as tk, ttk, messagebox, random, copy, Counter
# ==========================================

class Theme:
    BG = "#E8EDEA"          # พื้นหลังหน้าต่าง (เขียวเทาอ่อน)
    PANEL = "#F7F9F8"       # แผงควบคุม
    PAPER = "#FFFFFF"       # กระดาน
    INK = "#1F2A44"         # ตัวเลขโจทย์ / ข้อความหลัก
    MUTED = "#6B7A83"
    ACCENT = "#0E7C86"      # teal
    USER = "#2563EB"        # ตัวเลขที่ผู้เล่นใส่
    HINT = "#B45309"        # ตัวเลขจากคำใบ้
    DANGER = "#C0392B"
    WARN = "#D97706"
    OK = "#2E8B57"
    GRID_THIN = "#C5CFCB"
    GRID_BOLD = "#1F2A44"
    SEL = "#9ADBD3"         # ช่องที่เลือก
    PEER = "#EAF3F1"        # แถว/คอลัมน์/ช่องย่อยเดียวกัน
    SAME = "#CFE8E4"        # ตัวเลขเดียวกัน
    CONFLICT = "#F8CFCB"    # ตัวเลขซ้ำ
    FONT = "Segoe UI"


def shade(hex_color, factor):
    """ทำสีให้เข้มขึ้น (factor<1) หรืออ่อนลง (factor>1)"""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, int(v * factor))) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


class FlatButton(tk.Button):
    def __init__(self, master, bg, fg="white", size=11, **kw):
        super().__init__(master, bg=bg, fg=fg, activebackground=shade(bg, 0.88),
                         activeforeground=fg, relief="flat", bd=0, cursor="hand2",
                         padx=12, pady=7, font=(Theme.FONT, size, "bold"), **kw)
        self._bg, self._hover = bg, shade(bg, 0.92)
        self.bind("<Enter>", lambda e: self.config(bg=self._hover))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))


class PlayableSudokuApp:
    def __init__(self, root):
        self.root = root
        self.root.title("monSudokuV3")
        self.root.geometry("640x960")
        self.root.minsize(620, 920)
        self.root.configure(bg=Theme.BG)

        self.set_window_icon()

        self.puzzle_board = None
        self.solution_board = None
        self.user_board = None
        self.is_playing = False

        self.cages = []
        self.thermos = []
        self.modulos = []
        self.hinted_cells = set()

        self.hints_used = 0
        self.hint_limit = None  # None = ไม่จำกัด
        self.hint_limited_difficulties = {"ปานกลาง", "ยาก", "ยากมาก"}
        self.hint_limit_count = 3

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
            "ง่ายมาก": {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ง่าย":    {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ปานกลาง": {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ยาก":     {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05},
            "ยากมาก":  {"pop_size": 100, "gens": 500, "cx_rate": 0.8, "mut_rate": 0.3, "maintain": 0.05}
        }

        self.cell_size = 58
        self.margin = 14
        self.selected_cell = None

        self.setup_styles()
        self.create_ui()

    def set_window_icon(self):
        """ตั้งไอคอนหน้าต่าง/แถบงาน ใช้ app.ico (Windows) หรือ app.png เป็นตัวสำรอง"""
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MonSudokuV3.App")
        except Exception:
            pass

        ico_path = resource_path("app.ico")
        png_path = resource_path("app.png")

        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(default=ico_path)
                return
            except tk.TclError as e:
                print("iconbitmap error:", e)

        if os.path.exists(png_path):
            try:
                self.app_icon = tk.PhotoImage(file=png_path)
                self.root.iconphoto(True, self.app_icon)
                return
            except tk.TclError as e:
                print("iconphoto error:", e)

        print("ไม่พบไฟล์ไอคอน:", ico_path)

    def setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", fieldbackground="white", background="white",
                        bordercolor=Theme.GRID_THIN, arrowcolor=Theme.ACCENT, padding=5)
        self.root.option_add("*TCombobox*Listbox.font", (Theme.FONT, 11))

    # ================= Layout =================
    def create_ui(self):
        # ---- Header ----
        header = tk.Frame(self.root, bg=Theme.INK)
        header.pack(fill="x")
        tk.Label(header, text="monSudoku", font=(Theme.FONT, 22, "bold"),
                 bg=Theme.INK, fg="white").pack(side="left", padx=(20, 6), pady=12)
        tk.Label(header, text="Sudoku ที่ออกแบบกติกาด้วย GA", font=(Theme.FONT, 10),
                 bg=Theme.INK, fg="#9FB3C8").pack(side="left", pady=(10, 0))

        # ---- Settings panel ----
        panel = tk.Frame(self.root, bg=Theme.PANEL, highlightbackground=Theme.GRID_THIN, highlightthickness=1)
        panel.pack(fill="x", padx=16, pady=(14, 8))

        row1 = tk.Frame(panel, bg=Theme.PANEL)
        row1.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(row1, text="โหมดเกม", font=(Theme.FONT, 11, "bold"),
                 bg=Theme.PANEL, fg=Theme.INK, width=10, anchor="w").pack(side="left")
        self.mode_var = tk.StringVar(value="Classic")
        for text, val in (("Classic", "Classic"), ("monSudoku (กติกาจาก GA)", "Variant")):
            tk.Radiobutton(row1, text=text, variable=self.mode_var, value=val, indicatoron=0,
                           font=(Theme.FONT, 10, "bold"), bg="white", fg=Theme.INK,
                           selectcolor=Theme.SEL, activebackground=Theme.PEER,
                           relief="flat", bd=0, padx=14, pady=6, cursor="hand2",
                           highlightbackground=Theme.GRID_THIN, highlightthickness=1
                           ).pack(side="left", padx=(0, 6))

        row2 = tk.Frame(panel, bg=Theme.PANEL)
        row2.pack(fill="x", padx=14, pady=(6, 12))
        tk.Label(row2, text="ระดับความยาก", font=(Theme.FONT, 11, "bold"),
                 bg=Theme.PANEL, fg=Theme.INK, width=10, anchor="w").pack(side="left")
        self.diff_var = tk.StringVar(value="ปานกลาง")
        ttk.Combobox(row2, textvariable=self.diff_var, values=list(self.difficulty_clues.keys()),
                     state="readonly", width=12, font=(Theme.FONT, 11)).pack(side="left", padx=(0, 12))
        FlatButton(row2, Theme.ACCENT, text="เริ่มเกมใหม่", command=self.start_new_game).pack(side="right")
        # ---- Status ----
        self.status_label = tk.Label(self.root, text="เลือกโหมดและระดับความยาก แล้วกด 'เริ่มเกมใหม่'",
                                     font=(Theme.FONT, 11), fg=Theme.MUTED, bg=Theme.BG)
        self.status_label.pack(pady=(2, 6))

        # ---- Board ----
        board_size = self.cell_size * 9 + 2 * self.margin
        board_wrap = tk.Frame(self.root, bg=Theme.PAPER, highlightbackground=Theme.GRID_BOLD, highlightthickness=2)
        board_wrap.pack()
        self.canvas = tk.Canvas(board_wrap, width=board_size, height=board_size,
                                bg=Theme.PAPER, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Key>", self.on_key_press)

        # ---- Number pad ----
        pad = tk.Frame(self.root, bg=Theme.BG)
        pad.pack(pady=(12, 4))
        for n in range(1, 10):
            b = tk.Button(pad, text=str(n), font=(Theme.FONT, 15, "bold"), width=3,
                          bg="white", fg=Theme.USER, activebackground=Theme.SAME, relief="flat", bd=0,
                          cursor="hand2", highlightbackground=Theme.GRID_THIN, highlightthickness=1,
                          command=lambda v=n: self.input_number(v))
            b.grid(row=0, column=n - 1, padx=2)
        tk.Button(pad, text="⌫", font=(Theme.FONT, 14, "bold"), width=3, bg="white", fg=Theme.DANGER,
                  activebackground=Theme.CONFLICT, relief="flat", bd=0, cursor="hand2",
                  highlightbackground=Theme.GRID_THIN, highlightthickness=1,
                  command=lambda: self.input_number(0)).grid(row=0, column=9, padx=(8, 0))

        # ---- Actions ----
        actions = tk.Frame(self.root, bg=Theme.BG)
        actions.pack(pady=(10, 6))
        self.hint_button = FlatButton(actions, Theme.WARN, text="💡 ขอคำใบ้", command=self.give_hint)
        self.hint_button.grid(row=0, column=0, padx=5)
        FlatButton(actions, Theme.DANGER, text="🏳️ ยอมแพ้", command=self.surrender).grid(row=0, column=1, padx=5)
        FlatButton(actions, "#55656E", text="🔑 ดูเฉลย", command=self.ask_solution_code).grid(row=0, column=2, padx=5)
        FlatButton(actions, "#55656E", text="🗑️ ลบเลขบนกติกาพิเศษ", size=10,
                   command=self.clear_clues).grid(row=1, column=0, columnspan=3, pady=(8, 0), sticky="ew", padx=5)

        self.draw_empty_board()

    # ================= Game logic (เหมือนเดิม) =================
    def start_new_game(self):
        if self.is_playing:
            messagebox.showwarning(
                "กำลังเล่นอยู่",
                "คุณกำลังเล่นเกมอยู่ ต้องเล่นให้ชนะ หรือกดปุ่ม '🏳️ ยอมแพ้' ก่อน จึงจะเริ่มเกมใหม่ได้"
            )
            return

        mode = self.mode_var.get()
        diff = self.diff_var.get()
        min_c, max_c = self.difficulty_clues[diff]
        target_clues = random.randint(min_c, max_c)

        self.set_status(f"กำลังสร้างกระดาน ({mode} - {diff})... โปรดรอ", Theme.ACCENT)
        self.root.update()

        puzzle, solution, actual_clues = generate_sudoku(target_clues)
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
            self.set_status(f"รัน GA (POP={ga_params['pop_size']}, GENS={ga_params['gens']}) อาจใช้เวลาสักครู่...", Theme.ACCENT)
            self.root.update()

            designer = ConstraintDesignerGA(self.solution_board, rules, ga_params)
            best_genome = designer.search()

            self.set_status("กำลังแปลงพิกัดเป็นกติกา... โปรดรอสักครู่", Theme.ACCENT)
            self.root.update()
            self.cages, self.thermos, self.modulos = designer.decode(best_genome)
        else:
            self.cages, self.thermos, self.modulos = [], [], []

        self.is_playing = True
        self.selected_cell = None
        self.set_status(f"เกมเริ่มแล้ว! ระดับ {diff} (มี {actual_clues} ตัวเลข)", Theme.OK)
        self.render_board()

    def set_status(self, text, color=Theme.MUTED, bold=False):
        self.status_label.config(text=text, fg=color,
                                 font=(Theme.FONT, 12 if bold else 11, "bold" if bold else "normal"))

    def give_hint(self):
        if not self.is_playing: return

        if self.hint_limit is not None and self.hints_used >= self.hint_limit:
            messagebox.showinfo(
                "หมดสิทธิ์ขอคำใบ้",
                f"ระดับความยากนี้ขอคำใบ้ได้สูงสุด {self.hint_limit} ครั้ง คุณใช้ครบแล้ว"
            )
            return

        empty_or_wrong = [(r, c) for r in range(9) for c in range(9)
                          if self.puzzle_board[r][c] == 0
                          and self.user_board[r][c] != self.solution_board[r][c]]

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
            self.hint_button.config(text="💡 ขอคำใบ้")
        else:
            remaining = max(0, self.hint_limit - self.hints_used)
            self.hint_button.config(text=f"💡 ขอคำใบ้ ({remaining}/{self.hint_limit})")

    def surrender(self):
        if not self.is_playing: return
        self.is_playing = False
        self.user_board = copy.deepcopy(self.solution_board)
        self.selected_cell = None
        self.set_status("คุณยอมแพ้แล้ว! นี่คือเฉลย", Theme.DANGER)
        self.render_board()

    def clear_clues(self):
        if not self.is_playing: return
        confirm = messagebox.askyesno("ยืนยันการลบคำใบ้", "คุณต้องการลบตัวเลขคำใบ้ เฉพาะจุดที่มีกติกาพิเศษทับอยู่ใช่หรือไม่?")
        if confirm:
            special_rule_cells = set()
            for _, path, _ in self.cages:
                special_rule_cells.update(path)
            for path, _ in self.thermos:
                special_rule_cells.update(path)
            for (r, c), _ in self.modulos:
                special_rule_cells.add((r, c))

            cleared_count = 0
            for r, c in special_rule_cells:
                if self.puzzle_board[r][c] != 0:
                    self.puzzle_board[r][c] = 0
                    self.user_board[r][c] = 0
                    self.hinted_cells.discard((r, c))
                    cleared_count += 1

            self.selected_cell = None
            self.set_status(f"ลบคำใบ้บนกติกาพิเศษสำเร็จ (ลบไป {cleared_count} ตัวเลข)", Theme.WARN)
            self.render_board()

    def ask_solution_code(self):
        if self.solution_board is None:
            messagebox.showwarning("ยังไม่มีเกม", "กรุณาเริ่มเกมใหม่ก่อนดูเฉลย")
            return

        code_win = tk.Toplevel(self.root)
        code_win.title("กรอกรหัสเพื่อดูเฉลย")
        code_win.configure(bg=Theme.PANEL)
        code_win.resizable(False, False)
        code_win.transient(self.root)
        code_win.grab_set()

        tk.Label(code_win, text="🔒 กรอกรหัสเพื่อดูเฉลย", font=(Theme.FONT, 13, "bold"),
                 bg=Theme.PANEL, fg=Theme.INK).pack(padx=30, pady=(22, 10))

        code_var = tk.StringVar()
        entry = tk.Entry(code_win, textvariable=code_var, show="•", font=(Theme.FONT, 15),
                         justify="center", width=16, relief="flat",
                         highlightbackground=Theme.GRID_THIN, highlightcolor=Theme.ACCENT, highlightthickness=2)
        entry.pack(padx=30, pady=5, ipady=4)
        entry.focus_set()

        def submit(event=None):
            if code_var.get().strip() == "6640203094":
                code_win.destroy()
                self.show_solution_popup()
            else:
                messagebox.showerror("รหัสไม่ถูกต้อง", "รหัสที่กรอกไม่ถูกต้อง กรุณาลองใหม่อีกครั้ง", parent=code_win)
                code_var.set("")
                entry.focus_set()

        entry.bind("<Return>", submit)

        btn_frame = tk.Frame(code_win, bg=Theme.PANEL)
        btn_frame.pack(pady=(10, 22))
        FlatButton(btn_frame, Theme.ACCENT, text="ยืนยัน", command=submit, width=9).pack(side="left", padx=5)
        FlatButton(btn_frame, "#8A979E", text="ยกเลิก", command=code_win.destroy, width=9).pack(side="left", padx=5)

    def show_solution_popup(self):
        if self.solution_board is None:
            return

        sol_win = tk.Toplevel(self.root)
        sol_win.title("เฉลยปริศนา")
        sol_win.configure(bg=Theme.PANEL)
        sol_win.resizable(False, False)
        sol_win.transient(self.root)

        cell, margin = 42, 12
        board_px = cell * 9 + 2 * margin

        tk.Label(sol_win, text="เฉลยคำตอบทั้งหมด", font=(Theme.FONT, 14, "bold"),
                 bg=Theme.PANEL, fg=Theme.INK).pack(pady=(16, 4))

        canvas = tk.Canvas(sol_win, width=board_px, height=board_px, bg="white", highlightthickness=0)
        canvas.pack(padx=18, pady=10)

        for i in range(10):
            bold = i % 3 == 0
            col, w = (Theme.GRID_BOLD, 2) if bold else (Theme.GRID_THIN, 1)
            canvas.create_line(margin + i * cell, margin, margin + i * cell, margin + 9 * cell, width=w, fill=col)
            canvas.create_line(margin, margin + i * cell, margin + 9 * cell, margin + i * cell, width=w, fill=col)

        for r in range(9):
            for c in range(9):
                x, y = margin + c * cell + cell / 2, margin + r * cell + cell / 2
                given = self.puzzle_board[r][c] != 0
                canvas.create_text(x, y, text=str(self.solution_board[r][c]),
                                   font=(Theme.FONT, 17, "bold" if given else "normal"),
                                   fill=Theme.INK if given else Theme.ACCENT)

        FlatButton(sol_win, "#55656E", text="ปิดหน้าต่าง", command=sol_win.destroy, width=12).pack(pady=(0, 16))

    def check_win(self):
        if not self.is_playing: return
        for r in range(9):
            for c in range(9):
                if self.user_board[r][c] != self.solution_board[r][c]:
                    return
        self.is_playing = False
        self.selected_cell = None
        self.set_status("🎉 ยินดีด้วย! คุณแก้ปริศนาสำเร็จ 🎉", Theme.OK, bold=True)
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

    def input_number(self, n):
        """ใส่เลข (n=0 คือลบ) ใช้ร่วมกันระหว่างแป้นพิมพ์และปุ่มตัวเลขบนหน้าจอ"""
        if not self.is_playing or not self.selected_cell: return
        r, c = self.selected_cell
        if self.puzzle_board[r][c] != 0: return
        self.user_board[r][c] = n
        self.hinted_cells.discard((r, c))
        self.render_board()
        if n: self.check_win()

    def on_key_press(self, event):
        if not self.is_playing or not self.selected_cell: return
        r, c = self.selected_cell

        moves = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
        if event.keysym in moves:
            dr, dc = moves[event.keysym]
            self.selected_cell = ((r + dr) % 9, (c + dc) % 9)
            self.render_board()
        elif event.char and event.char in "123456789":
            self.input_number(int(event.char))
        elif event.keysym in ("BackSpace", "Delete"):
            self.input_number(0)

    def find_conflicts(self):
        """คืนเซตของช่องที่เลขซ้ำกับแถว/คอลัมน์/ช่องย่อย (เฉพาะที่ผู้เล่นใส่)"""
        bad = set()
        b = self.user_board
        for r in range(9):
            for c in range(9):
                v = b[r][c]
                if v == 0 or self.puzzle_board[r][c] != 0: continue
                for i in range(9):
                    if (i != c and b[r][i] == v) or (i != r and b[i][c] == v):
                        bad.add((r, c))
                sr, sc = 3 * (r // 3), 3 * (c // 3)
                for i in range(3):
                    for j in range(3):
                        rr, cc = sr + i, sc + j
                        if (rr, cc) != (r, c) and b[rr][cc] == v:
                            bad.add((r, c))
        return bad

    # ================= Rendering =================
    def draw_grid(self):
        s, m = self.cell_size, self.margin
        for i in range(10):
            bold = i % 3 == 0
            col, w = (Theme.GRID_BOLD, 3) if bold else (Theme.GRID_THIN, 1)
            self.canvas.create_line(m + i * s, m, m + i * s, m + 9 * s, width=w, fill=col, capstyle=tk.PROJECTING)
            self.canvas.create_line(m, m + i * s, m + 9 * s, m + i * s, width=w, fill=col, capstyle=tk.PROJECTING)

    def draw_empty_board(self):
        self.canvas.delete("all")
        self.draw_grid()

    def render_board(self):
        self.canvas.delete("all")
        s, m = self.cell_size, self.margin

        # 0. ไฮไลต์ช่อง (แถว/คอลัมน์/ช่องย่อย, เลขเดียวกัน, ช่องที่เลือก, เลขซ้ำ)
        if self.selected_cell and self.is_playing:
            sr, sc = self.selected_cell
            sel_val = self.user_board[sr][sc] if self.user_board else 0
            for r in range(9):
                for c in range(9):
                    fill = None
                    if r == sr or c == sc or (r // 3 == sr // 3 and c // 3 == sc // 3):
                        fill = Theme.PEER
                    if sel_val and self.user_board[r][c] == sel_val:
                        fill = Theme.SAME
                    if fill:
                        self.canvas.create_rectangle(m + c * s, m + r * s, m + (c + 1) * s, m + (r + 1) * s,
                                                     fill=fill, outline="")
            self.canvas.create_rectangle(m + sc * s, m + sr * s, m + (sc + 1) * s, m + (sr + 1) * s,
                                         fill=Theme.SEL, outline="")

        conflicts = self.find_conflicts() if (self.user_board and self.is_playing) else set()
        for r, c in conflicts:
            self.canvas.create_rectangle(m + c * s, m + r * s, m + (c + 1) * s, m + (r + 1) * s,
                                         fill=Theme.CONFLICT, outline="")

        # 1. ขอบกรง (cage)
        cage_inset = 4
        for t, path, col in self.cages:
            cage_cells = set(path)
            for r, c in path:
                x1, y1 = m + c * s + cage_inset, m + r * s + cage_inset
                x2, y2 = m + (c + 1) * s - cage_inset, m + (r + 1) * s - cage_inset
                if (r - 1, c) not in cage_cells:
                    self.canvas.create_line(x1, y1, x2, y1, fill=col, width=3, dash=(5, 3))
                if (r + 1, c) not in cage_cells:
                    self.canvas.create_line(x1, y2, x2, y2, fill=col, width=3, dash=(5, 3))
                if (r, c - 1) not in cage_cells:
                    self.canvas.create_line(x1, y1, x1, y2, fill=col, width=3, dash=(5, 3))
                if (r, c + 1) not in cage_cells:
                    self.canvas.create_line(x2, y1, x2, y2, fill=col, width=3, dash=(5, 3))

        # 2. Thermo
        for path, t_color in self.thermos:
            pts = []
            for r, c in path: pts.extend([m + c * s + s / 2, m + r * s + s / 2])
            if len(pts) >= 4:
                self.canvas.create_line(pts, fill=t_color, width=12, capstyle=tk.ROUND, joinstyle=tk.ROUND)
            if path:
                r0, c0 = path[0]
                bx, by = m + c0 * s + s / 2, m + r0 * s + s / 2
                self.canvas.create_oval(bx - 14, by - 14, bx + 14, by + 14, fill=t_color, outline=t_color)

        # 3. เส้นตาราง
        self.draw_grid()

        # 4. ผลรวมกรง
        cage_counts = Counter()
        for t, path, col in self.cages:
            if path:
                r0, c0 = path[0]
                offset_y = cage_counts[(r0, c0)] * 14
                cage_counts[(r0, c0)] += 1
                cx, cy = m + c0 * s + 4, m + r0 * s + 4 + offset_y
                self.canvas.create_rectangle(cx - 1, cy - 1, cx + 15, cy + 13, fill="white", outline="")
                self.canvas.create_text(cx + 1, cy + 1, text=str(t), anchor="nw", font=(Theme.FONT, 9, "bold"), fill=col)

        # 5. Modulo (O = คี่, E = คู่)
        mod_counts = Counter()
        for (r, c), (div, rem) in self.modulos:
            offset_y = mod_counts[(r, c)] * 18
            mod_counts[(r, c)] += 1
            x, y = m + c * s, m + r * s
            ox1, oy1 = x + s - 19, y + 4 + offset_y
            ox2, oy2 = x + s - 4, y + 19 + offset_y
            self.canvas.create_oval(ox1, oy1, ox2, oy2, fill="#EEF1F0", outline=Theme.MUTED)
            self.canvas.create_text((ox1 + ox2) / 2, (oy1 + oy2) / 2, text="O" if rem == 1 else "E",
                                    font=(Theme.FONT, 8, "bold"), fill=Theme.INK)

        # 6. ตัวเลข
        if self.user_board:
            for r in range(9):
                for c in range(9):
                    val = self.user_board[r][c]
                    if val == 0: continue
                    if self.puzzle_board[r][c] != 0:
                        color, weight = Theme.INK, "bold"
                    elif (r, c) in self.hinted_cells:
                        color, weight = Theme.HINT, "bold"
                    else:
                        color, weight = Theme.USER, "normal"
                    tx, ty = m + c * s + s / 2, m + r * s + s / 2
                    font = (Theme.FONT, 22, weight)
                    self.canvas.create_text(tx + 1, ty + 1, text=str(val), font=font, fill="white")
                    self.canvas.create_text(tx, ty, text=str(val), font=font, fill=color)


if __name__ == "__main__":
    root = tk.Tk()
    app = PlayableSudokuApp(root)
    root.mainloop()