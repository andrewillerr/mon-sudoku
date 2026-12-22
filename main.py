import random
import copy
import sys

# ==========================================
# ส่วนที่ 1: ขั้นตอนวิธีหลัก (Algorithm 2)
# ==========================================

def is_valid(board, r, c, num):
    """ตรวจสอบว่าการเติมตัวเลข num ในช่อง (r, c) ถูกต้องตามกฎซูโดกุหรือไม่"""
    for i in range(9):
        if board[r][i] == num or board[i][c] == num:
            return False
    # ตรวจสอบในตารางย่อย 3x3
    start_r, start_c = 3 * (r // 3), 3 * (c // 3)
    for i in range(3):
        for j in range(3):
            if board[start_r + i][start_c + j] == num:
                return False
    return True

def solve_board(board):
    """(Phase I) หาคำตอบแรกที่เป็นไปได้แบบสุ่ม"""
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                nums = list(range(1, 10))
                random.shuffle(nums) # สุ่มเพื่อความหลากหลายของกระดาน
                for num in nums:
                    if is_valid(board, r, c, num):
                        board[r][c] = num
                        if solve_board(board):
                            return True
                        board[r][c] = 0
                return False
    return True

def count_solutions(board, count):
    """ฟังก์ชันเพื่อนับจำนวนคำตอบของกระดาน เพื่อใช้ทำ Uniqueness Condition Check"""
    if count[0] > 1: # ถ้าเจอมากกว่า 1 คำตอบ ให้หยุดค้นหาทันที
        return count
        
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                for num in range(1, 10):
                    if is_valid(board, r, c, num):
                        board[r][c] = num
                        count_solutions(board, count)
                        board[r][c] = 0
                return count
    
    count[0] += 1
    return count

def generate_sudoku(difficulty_clues=35):
    """
    ขั้นตอน Algorithm 2 (Extended Procedure for Puzzle Generation)
    """
    # Phase I: สร้างกระดานเฉลยสมบูรณ์
    full_board = [[0] * 9 for _ in range(9)] # แก้ไขการสร้าง List
    solve_board(full_board)
    
    puzzle = copy.deepcopy(full_board)
    
    # สุ่มตำแหน่งเพื่อซ่อนตัวเลข
    positions = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(positions)
    
    clues_count = 81
    
    # Phase II: สร้างโจทย์ (ซ่อนตัวเลขและตรวจสอบความมีคำตอบเดียว)
    for r, c in positions:
        if clues_count <= difficulty_clues:
            break
            
        temp = puzzle[r][c]
        puzzle[r][c] = 0 # สมมติว่าซ่อนไว้
        
        # ตรวจสอบหาจำนวนคำตอบ (t)
        count = [0] # ใช้ List เพื่อ Pass by reference
        count_solutions(puzzle, count)
        
        # ถ้า t > 1 (มีหลายคำตอบ) ให้ดึงตัวเลขกลับมา (re-store)
        if count[0] > 1:
            puzzle[r][c] = temp 
        else:
            clues_count -= 1
            
    return puzzle, full_board

# ==========================================
# ส่วนที่ 2: ระบบเกมและการโต้ตอบกับผู้เล่น
# ==========================================

def print_board(board, initial_board=None):
    print("\n   0 1 2   3 4 5   6 7 8 (คอลัมน์)")
    print("  +-------+-------+-------+")
    for r in range(9):
        row_str = f"{r} | "
        for c in range(9):
            val = board[r][c]
            if val == 0:
                row_str += ". "
            else:
                row_str += f"{val} "
            if c % 3 == 2:
                row_str += "| "
        print(row_str)
        if r % 3 == 2:
            print("  +-------+-------+-------+")

def play_game():
    print("กำลังสร้างกระดานซูโดกุ (กรุณารอสักครู่)...")
    # ปรับจำนวนตัวเลขใบ้ (clues) ยิ่งน้อยยิ่งยาก
    puzzle, full_board = generate_sudoku(difficulty_clues=35) 
    current_board = copy.deepcopy(puzzle)
    initial_board = copy.deepcopy(puzzle)
    
    print("\n" + "="*40)
    print(" ยินดีต้อนรับสู่เกมซูโดกุ!")
    print("="*40)
    print("คำสั่งที่สามารถใช้ได้:")
    print(" - เติมเลข  : r c num (เช่น 0 5 9 คือเติมเลข 9 ในแถว 0 คอลัมน์ 5)")
    print(" - ลบเลข    : r c 0 (พิมพ์ 0 แทนเลขเพื่อลบ)")
    print(" - ตัวช่วย   : hint (สุ่มเติมเลข 1 ตัวที่ถูกต้องให้)")
    print(" - ตรวจสอบ : check (เช็คว่าตัวเลขที่เติมมาถูกต้องหรือไม่)")
    print(" - ยอมแพ้  : solve (แสดงเฉลยทั้งหมด)")
    print(" - ออกเกม  : quit")
    
    while True:
        print_board(current_board, initial_board)
        
        # ตรวจสอบการชนะ
        if current_board == full_board:
            print("\n🎉 ยินดีด้วย! คุณแก้ปริศนาสำเร็จแล้ว 🎉")
            break
            
        cmd = input("\nใส่คำสั่งของคุณ: ").strip().lower().split()
        
        if not cmd:
            continue
            
        action = cmd[0] # ดึงคำสั่งตัวแรก
        
        if action == "quit":
            print("ออกจากเกมแล้วครับ...")
            sys.exit()
            
        elif action == "solve":
            print("\n>> นี่คือเฉลยทั้งหมด:")
            print_board(full_board)
            break
            
        elif action == "check":
            errors = 0
            for r in range(9):
                for c in range(9):
                    if current_board[r][c] != 0 and current_board[r][c] != full_board[r][c]:
                        print(f"  [!] ตำแหน่ง แถว {r}, คอลัมน์ {c} ผิดครับ")
                        errors += 1
            if errors == 0:
                print(">> เยี่ยมมาก! ทุกตัวเลขที่คุณใส่มาถูกต้องทั้งหมด (แตะเพื่อลุยต่อ)")
            else:
                print(f">> พบตัวเลขที่ผิดทั้งหมด {errors} จุด")
                
        elif action == "hint":
            empty_cells = [(r, c) for r in range(9) for c in range(9) if current_board[r][c] == 0]
            if empty_cells:
                r, c = random.choice(empty_cells)
                current_board[r][c] = full_board[r][c]
                print(f">> [Hint] เติมเลข {full_board[r][c]} ที่แถว {r} คอลัมน์ {c} ให้แล้วครับ")
            else:
                print(">> ไม่มีช่องว่างเหลือให้ใส่คำใบ้แล้ว")
                
        elif len(cmd) == 3:
            try:
                # แก้ไข Index ให้ดึงตำแหน่งที่ 0, 1, 2 ตามลำดับ
                r, c, num = int(cmd[0]), int(cmd[1]), int(cmd[2]) 
                
                if r < 0 or r > 8 or c < 0 or c > 8:
                    print(">> กรุณาระบุแถวและคอลัมน์ระหว่าง 0 ถึง 8")
                    continue
                if num < 0 or num > 9:
                    print(">> กรุณาระบุตัวเลข 1 ถึง 9 (หรือ 0 เพื่อลบช่องนั้น)")
                    continue
                if initial_board[r][c] != 0:
                    print(">> ช่องนี้เป็นตัวเลขโจทย์ ไม่สามารถแก้ไขหรือลบได้ครับ")
                    continue
                
                current_board[r][c] = num
            except ValueError:
                print(">> รูปแบบคำสั่งไม่ถูกต้อง กรุณาลองใหม่")
        else:
            print(">> ไม่รู้จักคำสั่ง กรุณาลองใหม่")

if __name__ == "__main__":
    play_game()