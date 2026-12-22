"""
decoder.py
==========
ดึงเฉพาะส่วน "Decoder" (chromosome -> cages/thermos/modulos) ออกมาจาก
ConstraintDesignerGA เดิม โดยตัดของที่ไม่จำเป็นออกทั้งหมด:
  - ไม่ต้องมี tkinter (GUI) ในกระบวนการค้นหา
  - ไม่ต้องมี matplotlib (กราฟ)
  - ไม่ต้องมี deap (GA search / creator / toolbox)

เก็บไว้แค่สิ่งที่ decode() ใช้จริง ๆ คือ:
  - cage_templates
  - pick_cage_template()
  - run_dfs_thermo_overlap()
  - decode()

ใช้กรณีที่คุณมี "โครโมโซม" (chromosome) ที่ออกแบบเอง ไม่ได้มาจากการรัน GA
แล้วอยากรู้ว่าถ้าเอาโครโมโซมนั้นไปผ่าน decoder จะได้ cages / thermos /
modulos หน้าตาแบบไหน
"""

import random
from collections import Counter


def show_gui(base_grid, cages, thermos, modulos, size=9, screen_size=550, margin=20):
    """
    เปิดหน้าต่าง Tkinter วาดกระดาน 9x9 พร้อม cages/thermos/modulos
    (พอร์ตมาจาก SudokuDesignerGUI.draw_grid ของไฟล์เดิม แต่ทำงานแบบสแตนด์อโลน
    ไม่ต้องพึ่ง class GUI ทั้งก้อน — ใช้ได้ทันทีหลัง decoder.decode(...))
    """
    import tkinter as tk

    root = tk.Tk()
    root.title("Sudoku Decoder Preview")

    sub_size = int(size ** 0.5)
    cell_s = screen_size // size
    width = cell_s * size + 2 * margin

    canvas = tk.Canvas(root, width=width, height=width, bg="white")
    canvas.pack(padx=10, pady=10)

    # 1) เส้นขอบกรง (cage outlines)
    cell_drawn_count = Counter()
    for s, path, col in cages:
        for r, c in path:
            inset = 3 + (cell_drawn_count[(r, c)] * 5)
            cell_drawn_count[(r, c)] += 1
            x, y = margin + c * cell_s + inset, margin + r * cell_s + inset
            x2, y2 = margin + (c + 1) * cell_s - inset, margin + (r + 1) * cell_s - inset
            canvas.create_rectangle(x, y, x2, y2, fill="", outline=col, width=3, dash=(5, 3))

    # 2) เส้น + กระเปาะ thermo
    for path, t_color in thermos:
        pts = []
        for r, c in path:
            pts.extend([margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2])
        if len(pts) >= 4:
            canvas.create_line(pts, fill=t_color, width=12, capstyle=tk.ROUND, joinstyle=tk.ROUND)
        if path:
            # วาดกระเปาะเสมอ (แม้ path จะมีแค่ 1 ช่องก็วาด)
            r0, c0 = path[0]
            bx, by = margin + c0 * cell_s + cell_s / 2, margin + r0 * cell_s + cell_s / 2
            canvas.create_oval(bx - 14, by - 14, bx + 14, by + 14, fill=t_color, outline=t_color)

    # 3) เส้นตารางหลัก
    for i in range(size + 1):
        p = margin + i * cell_s
        w = 3 if i % sub_size == 0 else 1
        canvas.create_line(p, margin, p, margin + size * cell_s, width=w)
        canvas.create_line(margin, p, margin + size * cell_s, p, width=w)

    # 4) ตัวเลขผลรวมกรง
    cage_counts = Counter()
    for s, path, col in cages:
        if path:
            r0, c0 = path[0]
            offset_y = cage_counts[(r0, c0)] * 14
            cage_counts[(r0, c0)] += 1
            cx, cy = margin + c0 * cell_s + 4, margin + r0 * cell_s + 4 + offset_y
            canvas.create_rectangle(cx - 1, cy - 1, cx + 15, cy + 13, fill="white", outline="")
            canvas.create_text(cx + 1, cy + 1, text=str(s), anchor="nw", font=("Arial", 9, "bold"), fill=col)

    # 5) วงกลม modulo
    mod_counts = Counter()
    for (r, c), (div, rem) in modulos:
        offset_y = mod_counts[(r, c)] * 18
        mod_counts[(r, c)] += 1
        x, y = margin + c * cell_s, margin + r * cell_s
        ox1, oy1 = x + cell_s - 18, y + 4 + offset_y
        ox2, oy2 = x + cell_s - 4, y + 18 + offset_y
        canvas.create_oval(ox1, oy1, ox2, oy2, fill="#E0E0E0", outline="#666")
        txt = "O" if rem == 1 else "E"
        canvas.create_text((ox1 + ox2) / 2, (oy1 + oy2) / 2, text=txt, font=("Arial", 8, "bold"), fill="#222")

    # 6) ตัวเลขกลางกระดาน
    for r in range(size):
        for c in range(size):
            val = base_grid[r][c]
            if val != 0:
                tx, ty = margin + c * cell_s + cell_s / 2, margin + r * cell_s + cell_s / 2
                canvas.create_text(tx, ty, text=str(val), font=("Arial", 16, "bold"), fill="white")
                canvas.create_text(tx - 1, ty - 1, text=str(val), font=("Arial", 16, "bold"), fill="#111")

    root.mainloop()


class SudokuConstraintDecoder:
    """
    Decoder ล้วน ๆ: รับ base_grid + counts (n_cages, n_thermos, n_modulos)
    แล้วสามารถ decode(chromosome) เพื่อแปลง chromosome (list ของพิกัด r,c)
    ให้กลายเป็นกติกาจริงบนกระดาน (cages, thermos, modulos)
    """

    def __init__(self, base_grid, counts, size=9):
        self.grid = base_grid
        self.size = size
        self.n_cages, self.n_thermos, self.n_modulos = counts
        self.total_items = self.n_cages + self.n_thermos + self.n_modulos
        # จำนวนยีนทั้งหมดที่ chromosome ต้องมี (แต่ละ item ใช้ 2 ยีน คือ r, c)
        self.gene_len = self.total_items * 2

        self.cage_templates = [
            [(0, 0)],
            [(0, 0), (0, 1)],
            [(0, 0), (1, 0)],
            [(0, 0), (0, 1), (0, 2)],
            [(0, 0), (1, 0), (2, 0)],
            [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)],
            [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            [(0, 0), (0, 1), (1, 1), (1, 2)]
        ]

    # ------------------------------------------------------------------
    # helper: หา cage template ที่วางแล้วไม่หลุดขอบกระดาน และไม่ซ้อนทับกับ occupied
    # ------------------------------------------------------------------
    def pick_cage_template(self, r, c, occupied=None):
        if occupied is None:
            occupied = set()

        order = list(range(len(self.cage_templates)))
        random.shuffle(order)

        # 1. ค้นหากรงที่ไม่ตกขอบกระดาน AND ไม่ซ้อนทับกับกรงอื่น
        for t_idx in order:
            template = self.cage_templates[t_idx]
            cells = [(r + dr, c + dc) for dr, dc in template]
            in_bounds = all(0 <= nr < self.size and 0 <= nc < self.size for nr, nc in cells)
            no_overlap = not any((nr, nc) in occupied for nr, nc in cells)

            if in_bounds and no_overlap:
                return template

        # 2. [Fallback 1] กรณีแน่นจนหาแบบไม่ทับเลยไม่ได้ ให้เลือกทรงที่ไม่ตกขอบกระดานไว้ก่อน
        for t_idx in order:
            template = self.cage_templates[t_idx]
            cells = [(r + dr, c + dc) for dr, dc in template]
            in_bounds = all(0 <= nr < self.size and 0 <= nc < self.size for nr, nc in cells)
            if in_bounds:
                return template

        # 3. [Fallback 2] ปลอดภัยที่สุด คืนค่าเป็นกรง 1 ช่อง [(0, 0)]
        return self.cage_templates[0]

    # ------------------------------------------------------------------
    # helper: หาเส้นทาง thermometer ที่ยาวที่สุดจากจุด (r, c)
    # โดยหลีกเลี่ยงเฉพาะช่องเทอร์โมด้วยกันเอง (ไม่หลบ Cage)
    # ------------------------------------------------------------------
    def run_dfs_thermo_overlap(self, r, c, occupied=None, max_len=9):
        if occupied is None:
            occupied = set()

        # ลำดับการค้นหาแบบตายตัว: บน, ล่าง, ซ้าย, ขวา, NE, SE, NW, SW
        directions = [
            (-1, 0),  # 1. บน
            (1, 0),   # 2. ล่าง
            (0, -1),  # 3. ซ้าย
            (0, 1),   # 4. ขวา
            (-1, 1),  # 5. ตะวันออกเฉียงเหนือ (เฉียงขึ้นขวา)
            (1, 1),   # 6. ตะวันออกเฉียงใต้ (เฉียงลงขวา)
            (-1, -1), # 7. ตะวันตกเฉียงเหนือ (เฉียงขึ้นซ้าย)
            (1, -1)   # 8. ตะวันตกเฉียงใต้ (เฉียงลงซ้าย)
        ]
        memo = {}

        def longest_from(cr, cc, path_visited):
            if (cr, cc) in memo:
                return memo[(cr, cc)]

            dirs = directions[:]

            best_next = []
            for dr, dc in dirs:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    # เช็คว่าตัวเลขเพิ่มขึ้น + ไม่ทับเทอร์โมเส้นอื่น + ไม่วนทับเส้นทางตัวเอง
                    if (self.grid[nr][nc] > self.grid[cr][cc] and 
                        (nr, nc) not in occupied and 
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

    # ------------------------------------------------------------------
    # ตัวหลัก: รับ chromosome (list ของ int ความยาว = self.gene_len)
    # แล้วคืน cages, thermos, modulos
    # ------------------------------------------------------------------
    def decode(self, chromosome, for_eval=False, variant=0):
        """
        variant: จุดยึด (r,c) มาจาก chromosome เดิมเสมอ แต่ 'variant' ควบคุมว่า
        จะสุ่มรูปทรงกรง/เส้นทาง thermo แบบไหน — chromosome เดิม + variant เดิม
        จะได้ผลลัพธ์เดิมเป๊ะ (deterministic ตาม pair นี้) แต่เปลี่ยน variant
        (เช่น 0, 1, 2, ...) จะได้รูปทรงใหม่โดยจุดยึดยังอยู่ตำแหน่งเดิม
        """
        if len(chromosome) != self.gene_len:
            raise ValueError(
                f"ความยาว chromosome ไม่ตรง: ได้ {len(chromosome)} "
                f"แต่ต้องการ {self.gene_len} "
                f"(n_cages={self.n_cages} + n_thermos={self.n_thermos} "
                f"+ n_modulos={self.n_modulos}, x2 ต่อ item)"
            )

        current_state = random.getstate()
        random.seed(hash((tuple(chromosome), variant)))

        cages, thermos, modulos = [], [], []
        cage_palette = ["#D32F2F", "#1976D2", "#388E3C", "#FBC02D", "#8E24AA",
                        "#F57C00", "#0288D1", "#7CB342", "#C2185B", "#512DA8",
                        "#0097A6", "#E64A19"]
        thermo_palette = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0",
                          "#00BCD4", "#8D6E63", "#FFEB3B", "#F44336", "#3F51B5",
                          "#009688", "#795548"]

        occupied = set()         # รวมพิกัดที่ใช้งานทั้งหมด (สำหรับ eval)
        cage_occupied = set()    # บันทึกพิกัดเฉพาะกรง (ป้องกันกรงทับกรง)
        thermo_occupied = set()  # บันทึกพิกัดเฉพาะเทอร์โม (ป้องกันเทอร์โมทับเทอร์โม)
        
        total_req_cells = 0
        idx = 0

        # 1) วางกรง (Cages)
        placed_cages = []
        for i in range(self.n_cages):
            r, c = chromosome[idx], chromosome[idx + 1]
            idx += 2

            # เลือกรูปทรงกรงที่ไม่หลุดขอบและไม่ทับกรงเดิม
            template = self.pick_cage_template(r, c, cage_occupied)
            current_cage = []
            for dr, dc in template:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    current_cage.append((nr, nc))
                    cage_occupied.add((nr, nc))
                    occupied.add((nr, nc))
            total_req_cells += len(template)

            if current_cage:
                s = sum(self.grid[x][y] for x, y in current_cage)
                expanded_area = set((cr + dr, cc + dc) for cr, cc in current_cage
                                    for dr in [-1, 0, 1] for dc in [-1, 0, 1])
                used_colors = set(p_col for p_path, p_col in placed_cages
                                  if any(pc in expanded_area for pc in p_path))
                avail_colors = [col for col in cage_palette if col not in used_colors]
                chosen_col = avail_colors[0] if avail_colors else random.choice(cage_palette)

                placed_cages.append((current_cage, chosen_col))
                cages.append((s, current_cage, chosen_col))

        # 2) วางเทอร์โมมิเตอร์ (Thermos)
        placed_thermos = []
        
        # --- [ส่วนที่เพิ่มใหม่] เก็บพิกัดจุดเริ่มต้นของเทอร์โมทั้งหมดล่วงหน้า ---
        thermo_starts = set()
        temp_idx = idx
        for i in range(self.n_thermos):
            tr, tc = chromosome[temp_idx], chromosome[temp_idx + 1]
            thermo_starts.add((tr, tc))
            temp_idx += 2
            
        # จองพื้นที่จุดเริ่มต้นทั้งหมดใส่ใน thermo_occupied ทันที
        # เพื่อให้เวลาลากเส้น เส้นจะไม่สามารถลากผ่านจุดเหล่านี้ได้
        for ts in thermo_starts:
            thermo_occupied.add(ts)
        # ----------------------------------------------------------

        for i in range(self.n_thermos):
            r, c = chromosome[idx], chromosome[idx + 1]
            idx += 2

            # ค้นหาเส้นทาง (มันจะไม่เหยียบจุดเริ่มต้นอื่นแน่นอน เพราะเราจองไว้ใน thermo_occupied แล้ว)
            path = self.run_dfs_thermo_overlap(r, c, thermo_occupied)
                
            for pr, pc in path:
                thermo_occupied.add((pr, pc))
                occupied.add((pr, pc))

            expanded_area = set((cr + dr, cc + dc) for cr, cc in path
                                for dr in [-1, 0, 1] for dc in [-1, 0, 1])
            used_colors = set(p_col for p_path, p_col in placed_thermos
                              if any(pc in expanded_area for pc in p_path))
            avail_colors = [col for col in thermo_palette if col not in used_colors]
            chosen_col = avail_colors[0] if avail_colors else random.choice(thermo_palette)

            placed_thermos.append((path, chosen_col))
            thermos.append((path, chosen_col))
            total_req_cells += len(path)

        # 3) วางโมดูโล (Modulos)
        for i in range(self.n_modulos):
            r, c = chromosome[idx], chromosome[idx + 1]
            idx += 2
            modulos.append(((r, c), (2, self.grid[r][c] % 2)))
            occupied.add((r, c))
            total_req_cells += 1

        random.setstate(current_state)
        if for_eval:
            return cages, thermos, modulos, len(occupied), total_req_cells
        return cages, thermos, modulos


# ======================================================================
# ตัวอย่างการใช้งาน: เอา chromosome ที่คุณออกแบบเอง (ไม่ได้มาจาก GA) มา decode
# ======================================================================
if __name__ == "__main__":
    dummy_grid = [
        [5, 3, 4, 6, 7, 8, 9, 1, 2], [6, 7, 2, 1, 9, 5, 3, 4, 8], [1, 9, 8, 3, 4, 2, 5, 6, 7],
        [8, 5, 9, 7, 6, 1, 4, 2, 3], [4, 2, 6, 8, 5, 3, 7, 9, 1], [7, 1, 3, 9, 2, 4, 8, 5, 6],
        [9, 6, 1, 5, 3, 7, 2, 8, 4], [2, 8, 7, 4, 1, 9, 6, 3, 5], [3, 4, 5, 2, 8, 6, 1, 7, 9]
    ]

    counts = (12, 12, 12)
    decoder = SudokuConstraintDecoder(base_grid=dummy_grid, counts=counts, size=9)

    print(f"gene_len ที่ต้องใช้ = {decoder.gene_len} "
          f"(n_cages={counts[0]} + n_thermos={counts[1]} + n_modulos={counts[2]}, x2)")

    # === ตรงนี้ใส่ chromosome ที่คุณออกแบบเอง (list of int ยาว = gene_len) ===
    # แต่ละคู่ (r, c) คือพิกัดจุดยึด เรียงตามลำดับ: cage ทั้งหมด -> thermo ทั้งหมด -> modulo ทั้งหมด
    my_chromosome = [8, 7, 0, 1, 3, 1, 1, 6, 0, 7, 7, 7, 4, 8, 4, 3, 7, 6, 5, 1, 5, 6, 3, 2, 4, 5, 2, 0, 0, 8, 2, 6, 8, 0, 0, 5, 1, 4, 5, 7, 8, 3, 8, 1, 7, 4, 6, 4, 6, 5, 6, 8, 1, 2, 4, 0, 2, 4, 6, 2, 5, 5, 2, 3, 3, 7, 1, 1, 7, 2, 3, 3]
    # เปลี่ยนเลข variant ตรงนี้ (0, 1, 2, ...) เพื่อสุ่มรูปทรงกรง/thermo ใหม่
    # โดยจุดยึด (r,c) ยังอ้างอิงจาก my_chromosome เดิมทุกครั้ง
    VARIANT = 0
    cages, thermos, modulos = decoder.decode(my_chromosome, variant=VARIANT)

    print(f"\n=== variant={VARIANT} ===")
    print(f"\nได้ cages ทั้งหมด {len(cages)} กรง:")
    for s, path, col in cages:
        print(f"  sum={s}, cells={path}, color={col}")

    print(f"\nได้ thermos ทั้งหมด {len(thermos)} เส้น:")
    for path, col in thermos:
        print(f"  length={len(path)}, cells={path}, color={col}")

    print(f"\nได้ modulos ทั้งหมด {len(modulos)} จุด:")
    for (r, c), (div, rem) in modulos:
        label = "O (odd)" if rem == 1 else "E (even)"
        print(f"  ({r},{c}) -> {label}")

    # เปิด GUI แสดงผล (ต้องรันบนเครื่องที่มีจอ/มี display เท่านั้น)
    show_gui(dummy_grid, cages, thermos, modulos, size=9)