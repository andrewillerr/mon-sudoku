import csv

# ---------- Backtracking: สร้างทุก solution ----------
def is_valid(g, r, c, v):
    if v in g[r]:
        return False
    if any(g[i][c] == v for i in range(4)):
        return False
    br, bc = r - r % 2, c - c % 2
    return all(g[br + i][bc + j] != v for i in range(2) for j in range(2))

def all_solutions():
    sols = []
    g = [[0] * 4 for _ in range(4)]

    def rec(pos):
        if pos == 16:
            sols.append([row[:] for row in g])
            return
        r, c = divmod(pos, 4)
        for v in range(1, 5):
            if is_valid(g, r, c, v):
                g[r][c] = v
                rec(pos + 1)
                g[r][c] = 0

    rec(0)
    return sols

# ---------- เจาะตามตำแหน่งที่กำหนด ----------


KEEP = {(0, 1), (0, 3), (2, 1), (2, 3)}   # ช่องขวาบนของแต่ละบล็อกย่อย

def make_simple(sol):
    """เจาะช่องขวาบนของแต่ละบล็อกทิ้ง -> เหลือ 12 clue"""
    return [[0 if (r, c) in KEEP else sol[r][c] for c in range(4)]
            for r in range(4)]

def make_severe(sol):
    """เหลือเฉพาะช่องขวาบนของแต่ละบล็อก -> 4 clue"""
    return [[sol[r][c] if (r, c) in KEEP else 0 for c in range(4)]
            for r in range(4)]

# ---------- แปลงเป็นข้อความอ่านง่าย: "1234/3412/2143/4321" ----------
def to_str(g):
    return "/".join("".join(map(str, row)) for row in g)

def flat(g):
    return [v for row in g for v in row]

# ---------- main ----------
if __name__ == "__main__":
    sols = all_solutions()
    print("จำนวน solution ทั้งหมด:", len(sols))   # 288

    cells = [f"{r}{c}" for r in range(4) for c in range(4)]
    header = (["id", "solution_id", "level", "level_name", "n_clues",
               "puzzle", "solution"]
              + [f"p{x}" for x in cells]       # puzzle ทีละช่อง (0 = ว่าง)
              + [f"s{x}" for x in cells])      # solution ทีละช่อง

    rows = []
    for level, name, fn in ((0, "simple", make_simple), (1, "severe", make_severe)):
        for sid, s in enumerate(sols):
            p = fn(s)
            n_clues = sum(v != 0 for v in flat(p))
            rows.append([len(rows), sid, level, name, n_clues,
                         to_str(p), to_str(s)] + flat(p) + flat(s))

    # utf-8-sig เพื่อให้ Excel เปิดแล้วไม่เพี้ยน
    with open("sudoku4x4_576.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print("บันทึก sudoku4x4_576.csv :", len(rows), "แถว")  # 576