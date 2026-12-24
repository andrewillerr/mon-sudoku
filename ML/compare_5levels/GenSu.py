import random
import copy
import pandas as pd
import numpy as np

def is_valid(board, row, col, num):
    """ตรวจสอบว่าตัวเลข num สามารถวางในตำแหน่ง (row, col) ได้หรือไม่"""
    for i in range(9):
        if board[row][i] == num or board[i][col] == num:
            return False
            
    start_row, start_col = 3 * (row // 3), 3 * (col // 3)
    for i in range(3):
        for j in range(3):
            if board[start_row + i][start_col + j] == num:
                return False
    return True

def solve_sudoku_randomized(board):
    """แก้/สร้างตาราง Sudoku แบบสุ่มตัวเลือก เพื่อใช้สร้างเฉลย (Full Board)"""
    for row in range(9):
        for col in range(9):
            if board[row][col] == 0:
                nums = list(range(1, 10))
                random.shuffle(nums) # สุ่มลำดับเลขเพื่อให้ออกมาเป็นตารางที่ไม่ซ้ำกัน
                for num in nums:
                    if is_valid(board, row, col, num):
                        board[row][col] = num
                        if solve_sudoku_randomized(board):
                            return True
                        board[row][col] = 0
                return False
    return True

def generate_full_board():
    """สร้างตาราง Sudoku ที่สมบูรณ์แบบ (เฉลยเต็ม 81 ช่อง)"""
    board = [[0] * 9 for _ in range(9)]
    solve_sudoku_randomized(board)
    return board

def board_to_string(board):
    """แปลงตาราง 2D ให้เป็นสตริงความยาว 81 ตัวอักษร"""
    return "".join(str(cell) for row in board for cell in row)

def create_puzzle(full_board, target_clues):
    """
    สร้างโจทย์โดยการสุ่มลบตัวเลขออกจากเฉลยจนเหลือจำนวนคำใบ้ (Clues) ตามที่กำหนด
    """
    puzzle = copy.deepcopy(full_board)
    positions = [(r, c) for r in range(9) for c in range(9)]
    random.shuffle(positions)
    
    current_clues = 81
    for r, c in positions:
        if current_clues <= target_clues:
            break
        puzzle[r][c] = 0
        current_clues -= 1
        
    return puzzle

DIFFICULTY_CONFIG = {
    "1_Easy": {"clues_range": (46, 52), "desc": "โจทย์ง่าย (คำใบ้ 46-52 ช่อง)"},
    "2_Medium": {"clues_range": (38, 45), "desc": "โจทย์ปานกลาง (คำใบ้ 38-45 ช่อง)"},
    "3_Hard": {"clues_range": (32, 37), "desc": "โจทย์ยาก (คำใบ้ 32-37 ช่อง)"},
    "4_Expert": {"clues_range": (28, 31), "desc": "โจทย์ผู้เชี่ยวชาญ (คำใบ้ 28-31 ช่อง)"},
    "5_Evil": {"clues_range": (22, 27), "desc": "โจทย์ระดับโหด (คำใบ้ 22-27 ช่อง)"}
}

def generate_sudoku_csv(samples_per_level=100, output_file="sudoku_dataset_5levels.csv"):
    """
    ฟังก์ชันหลักในการสร้างชุดข้อมูล Sudoku CSV 5 ระดับความยาก
    """
    dataset = []
    print(f"กำลังสร้างชุดข้อมูล Sudoku ระดับละ {samples_per_level} ตัวอย่าง (รวม {samples_per_level * 5} โจทย์)...")
    
    for level_name, config in DIFFICULTY_CONFIG.items():
        min_clues, max_clues = config["clues_range"]
        print(f"  - กำลังสร้างระดับ {level_name} ({config['desc']})...")
        
        for i in range(samples_per_level):
            # 1. สร้างเฉลยสมบูรณ์
            full_board = generate_full_board()
            solution_str = board_to_string(full_board)
            
            # 2. สุ่มจำนวนคำใบ้ตามระดับความยาก
            target_clues = random.randint(min_clues, max_clues)
            
            # 3. เจาะช่องว่างเพื่อสร้างโจทย์
            puzzle_board = create_puzzle(full_board, target_clues)
            puzzle_str = board_to_string(puzzle_board)
            
            dataset.append({
                "puzzle": puzzle_str,
                "solution": solution_str,
                "difficulty_level": level_name,
                "clues_count": target_clues,
                "empty_cells": 81 - target_clues
            })

    df = pd.DataFrame(dataset)
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"\nสร้างชุดข้อมูลสำเร็จแล้ว! บันทึกลงไฟล์: {output_file}")
    print("\nตัวอย่างโครงสร้างข้อมูล (5 แถวแรก):")
    print(df.head())
    
    return df

if __name__ == "__main__":
    # สามารถปรับจำนวน samples_per_level ได้ตามต้องการ (เช่น 100, 1000, 5000)
    df_result = generate_sudoku_csv(samples_per_level=200, output_file="sudoku_dataset_5levels.csv")



### โครงสร้างของ CSV ที่ได้จากสคริปต์นี้:

# | คอลัมน์ | คำอธิบาย | ตัวอย่างข้อมูล |
# | :--- | :--- | :--- |
# | `puzzle` | สตริงโจทย์ 81 ตัวอักษร (`0` แทนช่องว่าง) | `003020600900305001001806400...` |
# | `solution` | สตริงเฉลยสมบูรณ์ 81 ตัวอักษร | `483921657967345281251876493...` |
# | `difficulty_level` | ระดับความยาก (`1_Easy` ถึง `5_Evil`) | `3_Hard` |
# | `clues_count` | จำนวนตัวเลขที่มีให้ในโจทย์ | `34` |
# | `empty_cells` | จำนวนช่องว่างที่ต้องเว้นไว้เดา | `47` |

# ---

### แหล่งดาวน์โหลด Dataset สำเร็จรูปขนาดใหญ่ (หากต้องการใช้หลักแสน/ล้านกระดาน)
# หากคุณต้องการข้อมูลขนาดใหญ่มากสำหรับ Train โมเดล Deep Learning หรือ XGBoost สามารถดาวน์โหลด CSV สำเร็จรูปจาก Open Dataset ได้โดยตรง:

# 1. **Kaggle: 1 Million Sudoku Games**
#    * มี 1,000,000 โจทย์ พร้อมคอลัมน์ `quizzes` และ `solutions`
#    * พิกัด: `kaggle.com/datasets/bryanpark/sudoku`
# 2. **Kaggle: 3 Million Sudoku Puzzles with Difficulty Ratings**
#    * มีแบ่งระดับความยากแบบเป็นตัวเลข Rating และ Clues Count ชัดเจน